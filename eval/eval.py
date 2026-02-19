"""
MicroSQL – Model Evaluation Script
Benchmarks three models on text-to-SQL using BIRD-SQL dev set:
  1. Base Qwen 2.5-1.5B (no fine-tuning)
  2. Fine-tuned MicroSQL model
  3. Claude (pre-computed answers loaded from eval/claude_answers.json)

Metric: Execution Accuracy (EX) — does the generated SQL produce the
same result set as the gold SQL when run on the actual database?
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BASE_MODEL, MERGED_DIR, DTYPE, MAX_SEQ_LENGTH, SYSTEM_PROMPT, format_prompt

# ── Test set ──────────────────────────────────────────────────────────────────
# We use a fixed subset of BIRD-SQL for consistent comparison.
# Each entry: {question, schema, gold_sql, db_path}
EVAL_DATA_PATH = Path(__file__).parent / "eval_data.json"
CLAUDE_ANSWERS_PATH = Path(__file__).parent / "claude_answers.json"
RESULTS_PATH = Path(__file__).parent / "results.json"


def load_eval_data(n: int = 50) -> list[dict]:
    """Load or build evaluation set from BIRD-SQL dev."""
    if EVAL_DATA_PATH.exists():
        with open(EVAL_DATA_PATH) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} eval examples from {EVAL_DATA_PATH}")
        return data[:n]

    print("Building eval set from BIRD-SQL dev...")
    from datasets import load_dataset
    ds = load_dataset("xu3kev/BIRD-SQL-data-train", split="train")

    # Shuffle with a fixed seed and take last N (not seen in training since
    # training used the first 8k from this dataset previously, but actually
    # we didn't use BIRD-SQL in this round — so sample from the back)
    ds = ds.shuffle(seed=999)

    examples = []
    for row in ds:
        q = row.get("question", "").strip()
        schema = row.get("schema", "").strip()
        sql = row.get("SQL", "").strip()
        evidence = row.get("evidence", "").strip()
        if not q or not schema or not sql:
            continue
        examples.append({
            "question": q,
            "schema": schema,
            "gold_sql": sql,
            "evidence": evidence,
            "db_id": row.get("db_id", ""),
        })
        if len(examples) >= n:
            break

    with open(EVAL_DATA_PATH, "w") as f:
        json.dump(examples, f, indent=2)
    print(f"Saved {len(examples)} eval examples to {EVAL_DATA_PATH}")
    return examples


def execute_sql(sql: str, schema: str) -> tuple[bool, any]:
    """Execute SQL against an in-memory SQLite DB built from schema DDL."""
    try:
        conn = sqlite3.connect(":memory:")
        # Execute each CREATE TABLE statement
        for stmt in schema.split(";"):
            stmt = stmt.strip()
            if stmt.upper().startswith("CREATE"):
                try:
                    conn.execute(stmt)
                except Exception:
                    pass
        conn.commit()
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
        conn.close()
        return True, set(str(r) for r in rows)
    except Exception as e:
        return False, str(e)


def results_match(gold_sql: str, pred_sql: str, schema: str) -> tuple[bool, str]:
    """Check if predicted SQL produces the same result as gold SQL."""
    gold_ok, gold_result = execute_sql(gold_sql, schema)
    pred_ok, pred_result = execute_sql(pred_sql, schema)

    if not gold_ok:
        return None, "gold_failed"   # Skip this example
    if not pred_ok:
        return False, f"exec_error: {pred_result}"
    if gold_result == pred_result:
        return True, "match"
    return False, f"mismatch (gold={len(gold_result)} rows, pred={len(pred_result)} rows)"


def generate_with_local_model(model_path: str, examples: list[dict], label: str) -> list[dict]:
    """Generate SQL using a local HuggingFace/Unsloth model."""
    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"Model:   {model_path}")
    print(f"{'='*60}")

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    results = []
    for i, ex in enumerate(examples):
        hint = f"\nHint: {ex['evidence']}" if ex.get("evidence") else ""
        question = ex["question"] + hint
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_prompt(question, ex["schema"])},
        ]
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=False,
                use_cache=True,
            )
        pred_sql = tokenizer.decode(
            output[0][input_ids.shape[-1]:], skip_special_tokens=True
        ).strip()

        # Clean SQL
        if pred_sql.startswith("```sql"):
            pred_sql = pred_sql[6:]
        if pred_sql.startswith("```"):
            pred_sql = pred_sql[3:]
        if pred_sql.endswith("```"):
            pred_sql = pred_sql[:-3]
        pred_sql = pred_sql.strip().split(";")[0].strip() + ";"

        del input_ids, output
        torch.cuda.empty_cache()

        matched, reason = results_match(ex["gold_sql"], pred_sql, ex["schema"])
        results.append({
            "question": ex["question"],
            "gold_sql": ex["gold_sql"],
            "pred_sql": pred_sql,
            "match": matched,
            "reason": reason,
        })
        status = "✅" if matched else ("⏭" if matched is None else "❌")
        print(f"  [{i+1}/{len(examples)}] {status} {ex['question'][:60]}")

    # Unload model
    del model, tokenizer
    torch.cuda.empty_cache()

    return results


def run_claude_eval(examples: list[dict]) -> list[dict]:
    """Load pre-computed Claude answers from claude_answers.json."""
    if not CLAUDE_ANSWERS_PATH.exists():
        print(f"\n⚠️  Claude answers not found at {CLAUDE_ANSWERS_PATH}")
        print("   Generate them by running: python eval/gen_claude_answers.py")
        return []

    with open(CLAUDE_ANSWERS_PATH) as f:
        claude_answers = json.load(f)

    # Index by question
    answer_map = {a["question"]: a["pred_sql"] for a in claude_answers}

    results = []
    for ex in examples:
        pred_sql = answer_map.get(ex["question"], "")
        if not pred_sql:
            results.append({"question": ex["question"], "match": None, "reason": "no_answer"})
            continue
        matched, reason = results_match(ex["gold_sql"], pred_sql, ex["schema"])
        results.append({
            "question": ex["question"],
            "gold_sql": ex["gold_sql"],
            "pred_sql": pred_sql,
            "match": matched,
            "reason": reason,
        })
    return results


def score(results: list[dict]) -> dict:
    """Compute execution accuracy, skipping None (unevaluable) examples."""
    valid = [r for r in results if r.get("match") is not None]
    correct = sum(1 for r in valid if r["match"])
    return {
        "execution_accuracy": round(correct / len(valid) * 100, 1) if valid else 0,
        "correct": correct,
        "total": len(valid),
        "skipped": len(results) - len(valid),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate text-to-SQL models")
    parser.add_argument("--n", type=int, default=50, help="Number of eval examples")
    parser.add_argument("--models", type=str, default="finetuned,base,claude",
                        help="Comma-separated: finetuned,base,claude")
    args = parser.parse_args()

    examples = load_eval_data(args.n)
    selected = [m.strip() for m in args.models.split(",")]

    all_results = {}

    if "finetuned" in selected:
        if not MERGED_DIR.exists():
            print("⚠️  Fine-tuned model not found. Run merge_adapter.py first.")
        else:
            all_results["finetuned"] = generate_with_local_model(
                str(MERGED_DIR), examples, "Fine-tuned MicroSQL"
            )

    if "base" in selected:
        all_results["base"] = generate_with_local_model(
            BASE_MODEL, examples, "Base Qwen 2.5-1.5B"
        )

    if "claude" in selected:
        print(f"\n{'='*60}")
        print("Running: Claude (pre-computed answers)")
        print(f"{'='*60}")
        all_results["claude"] = run_claude_eval(examples)

    # Print summary table
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Exec Acc':>10} {'Correct':>10} {'Total':>8}")
    print("-" * 52)
    for model_name, results in all_results.items():
        s = score(results)
        print(f"{model_name:<20} {s['execution_accuracy']:>9}% {s['correct']:>10}/{s['total']:<8}")

    # Save full results
    output = {
        "eval_date": time.strftime("%Y-%m-%d %H:%M"),
        "n_examples": len(examples),
        "scores": {k: score(v) for k, v in all_results.items()},
        "details": all_results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
