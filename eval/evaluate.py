"""
Execution-Accuracy Evaluation Harness for MicroSQL.
Runs generated SQL against real Spider SQLite databases and compares
result sets with gold SQL — not just string matching.
"""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADAPTER_DIR,
    BASE_MODEL,
    DATASET_NAME,
    DTYPE,
    LOAD_IN_4BIT,
    MAX_SEQ_LENGTH,
    MERGED_DIR,
    SPIDER_DB_DIR,
    SYSTEM_PROMPT,
    format_prompt,
)


def execute_sql(db_path: str, sql: str, timeout: float = 5.0) -> tuple[bool, list | str]:
    """
    Execute SQL against a SQLite database.
    Returns (success, results_or_error).
    """
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA busy_timeout = 5000;")
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        conn.close()
        return True, results
    except Exception as e:
        return False, str(e)


def results_match(results_a: list, results_b: list) -> bool:
    """
    Compare two SQL result sets, ignoring row order.
    Converts all values to strings for robust comparison.
    """
    def normalize(results):
        return sorted([tuple(str(v) for v in row) for row in results])

    return normalize(results_a) == normalize(results_b)


def load_model(model_path: str):
    """Load the fine-tuned model for inference."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    FastLanguageModel.for_inference(model)

    from unsloth.chat_templates import get_chat_template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    return model, tokenizer


def generate_sql(model, tokenizer, question: str, schema: str) -> str:
    """Generate SQL from a question and schema using the fine-tuned model."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_prompt(question, schema)},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(
        input_ids=input_ids,
        max_new_tokens=256,
        temperature=0.1,
        top_p=0.95,
        do_sample=True,
        use_cache=True,
    )

    # Decode only the generated tokens (skip the prompt)
    response = tokenizer.decode(
        output[0][input_ids.shape[-1]:],
        skip_special_tokens=True,
    ).strip()

    # Clean up: extract just the SQL (remove markdown fencing if present)
    if response.startswith("```sql"):
        response = response[6:]
    if response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]

    return response.strip()


def find_db_path(db_id: str, spider_db_dir: Path) -> Optional[str]:
    """Find the SQLite database file for a given db_id."""
    # Try common patterns
    candidates = [
        spider_db_dir / db_id / f"{db_id}.sqlite",
        spider_db_dir / "database" / db_id / f"{db_id}.sqlite",
        spider_db_dir / db_id / f"{db_id}.db",
    ]
    for path in candidates:
        if path.exists():
            return str(path)

    # Search recursively
    for path in spider_db_dir.rglob(f"{db_id}.sqlite"):
        return str(path)
    for path in spider_db_dir.rglob(f"{db_id}.db"):
        return str(path)

    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate MicroSQL execution accuracy")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to model (merged or adapter). Auto-detects.")
    parser.add_argument("--limit", type=int, default=None, help="Limit eval examples")
    parser.add_argument("--spider-db-dir", type=str, default=str(SPIDER_DB_DIR))
    parser.add_argument("--output", type=str, default="eval_results.json",
                        help="Output file for detailed results")
    parser.add_argument("--skip-execution", action="store_true",
                        help="Skip SQL execution (only measure generation)")
    args = parser.parse_args()

    # Auto-detect model path
    model_path = args.model_path
    if model_path is None:
        if MERGED_DIR.exists() and any(MERGED_DIR.iterdir()):
            model_path = str(MERGED_DIR)
            print(f"Using merged model: {model_path}")
        elif ADAPTER_DIR.exists() and any(ADAPTER_DIR.iterdir()):
            model_path = str(ADAPTER_DIR)
            print(f"Using adapter model: {model_path}")
        else:
            print("❌ No fine-tuned model found.")
            print("   Run training first: python -m train.train_qlora")
            sys.exit(1)

    spider_db_dir = Path(args.spider_db_dir)

    # Load model
    print(f"Loading model from {model_path}...")
    model, tokenizer = load_model(model_path)
    print("✅ Model loaded\n")

    # Load validation data
    from datasets import load_dataset
    print(f"Loading validation data from {DATASET_NAME}...")
    ds = load_dataset(DATASET_NAME)

    val_ds = ds.get("validation", ds.get("dev", None))
    if val_ds is None:
        print("⚠️  No validation split found, using test or first split")
        first_key = [k for k in ds.keys() if k != "train"]
        val_ds = ds[first_key[0]] if first_key else ds[list(ds.keys())[0]]

    if args.limit:
        val_ds = val_ds.select(range(min(args.limit, len(val_ds))))

    print(f"Evaluating on {len(val_ds)} examples...\n")

    # ── Evaluation loop ──────────────────────────────────────────────────
    results = []
    stats = {
        "total": len(val_ds),
        "exact_match": 0,
        "execution_accuracy": 0,
        "valid_sql": 0,
        "gold_execution_failed": 0,
        "db_not_found": 0,
    }

    for i, example in enumerate(val_ds):
        question = example.get("question", "")
        gold_sql = example.get("query", "")
        db_id = example.get("db_id", "")
        schema = example.get("schema", example.get("context", example.get("db_schema", "")))
        if not schema:
            schema = f"-- Database: {db_id}"

        # Generate SQL
        start_time = time.time()
        predicted_sql = generate_sql(model, tokenizer, question, schema)
        gen_time = time.time() - start_time

        result = {
            "index": i,
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "predicted_sql": predicted_sql,
            "generation_time_s": round(gen_time, 3),
            "exact_match": False,
            "execution_match": None,
            "predicted_valid": None,
            "error": None,
        }

        # Exact match (normalized)
        if predicted_sql.strip().lower() == gold_sql.strip().lower():
            result["exact_match"] = True
            stats["exact_match"] += 1

        # Execution accuracy
        if not args.skip_execution:
            db_path = find_db_path(db_id, spider_db_dir)
            if db_path is None:
                result["error"] = f"DB not found: {db_id}"
                stats["db_not_found"] += 1
            else:
                # Execute predicted SQL
                pred_ok, pred_results = execute_sql(db_path, predicted_sql)
                result["predicted_valid"] = pred_ok
                if pred_ok:
                    stats["valid_sql"] += 1

                # Execute gold SQL
                gold_ok, gold_results = execute_sql(db_path, gold_sql)
                if not gold_ok:
                    result["error"] = f"Gold SQL failed: {gold_results}"
                    stats["gold_execution_failed"] += 1
                elif pred_ok:
                    # Compare results
                    match = results_match(pred_results, gold_results)
                    result["execution_match"] = match
                    if match:
                        stats["execution_accuracy"] += 1
                else:
                    result["error"] = f"Predicted SQL failed: {pred_results}"

        results.append(result)

        # Progress
        status = "✅" if result.get("execution_match") else ("⚠️" if result.get("predicted_valid") else "❌")
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  [{i+1}/{len(val_ds)}] {status} {db_id}: {question[:60]}...")

    # ── Report ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    total = stats["total"]
    evaluable = total - stats["db_not_found"] - stats["gold_execution_failed"]

    print(f"\n  Total examples:       {total}")
    print(f"  DBs not found:        {stats['db_not_found']}")
    print(f"  Gold SQL failures:    {stats['gold_execution_failed']}")
    print(f"  Evaluable:            {evaluable}")
    print()

    if evaluable > 0 and not args.skip_execution:
        exec_acc = stats["execution_accuracy"] / evaluable * 100
        valid_rate = stats["valid_sql"] / evaluable * 100
        exact_rate = stats["exact_match"] / total * 100
        print(f"  📊 Execution Accuracy:  {exec_acc:.1f}%  ({stats['execution_accuracy']}/{evaluable})")
        print(f"  📊 Valid SQL Rate:       {valid_rate:.1f}%  ({stats['valid_sql']}/{evaluable})")
        print(f"  📊 Exact Match:          {exact_rate:.1f}%  ({stats['exact_match']}/{total})")
    else:
        exact_rate = stats["exact_match"] / total * 100
        print(f"  📊 Exact Match:  {exact_rate:.1f}%  ({stats['exact_match']}/{total})")

    print()

    # Save detailed results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump({"stats": stats, "results": results}, f, indent=2)
    print(f"  Detailed results saved to {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
