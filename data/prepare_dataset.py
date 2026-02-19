"""
Prepare combined text-to-SQL dataset for fine-tuning.
Merges BIRD-SQL, Gretel Synthetic, and Spider datasets into ChatML format.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset, concatenate_datasets, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATA_DIR,
    SYSTEM_PROMPT,
    format_prompt,
)

# Dataset registry: name → (hf_id, field_mapping)
DATASETS = {
    "bird": {
        "hf_id": "xu3kev/BIRD-SQL-data-train",
        "question": "question",
        "schema": "schema",
        "sql": "SQL",
        "evidence": "evidence",
    },
    "gretel": {
        "hf_id": "gretelai/synthetic_text_to_sql",
        "question": "sql_prompt",
        "schema": "sql_context",
        "sql": "sql",
        "evidence": None,
    },
    "spider": {
        "hf_id": "b-mc2/sql-create-context",
        "question": "question",
        "schema": "context",
        "sql": "answer",
        "evidence": None,
    },
}


def normalize_example(example: dict, ds_config: dict) -> dict:
    """Normalize any dataset into a common format."""
    question = example.get(ds_config["question"], "")
    schema = example.get(ds_config["schema"], "")
    sql = example.get(ds_config["sql"], "")
    evidence = ""
    if ds_config.get("evidence"):
        evidence = example.get(ds_config["evidence"], "") or ""
    return {
        "question": question,
        "schema": schema,
        "sql": sql,
        "evidence": evidence,
    }


def build_conversation(example: dict) -> dict:
    """Convert a normalized example into ChatML conversation format."""
    question = example["question"]
    schema = example["schema"]
    sql = example["sql"]
    evidence = example.get("evidence", "")

    if evidence and evidence.strip():
        full_question = f"{question}\nHint: {evidence.strip()}"
    else:
        full_question = question

    user_message = format_prompt(full_question, schema)
    return {
        "conversations": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": sql},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare combined dataset for fine-tuning")
    parser.add_argument("--limit", type=int, default=None, help="Limit examples per dataset (for testing)")
    parser.add_argument("--limit-per-dataset", type=int, default=8000,
                        help="Cap each dataset to this many examples for balanced diversity (default: 8000)")
    parser.add_argument("--output-dir", type=str, default=str(DATA_DIR / "processed"), help="Output directory")
    parser.add_argument("--preview", action="store_true", help="Print a few examples and exit")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split ratio")
    parser.add_argument("--datasets", type=str, default="gretel,spider",
                        help="Comma-separated list of datasets to include (bird,gretel,spider)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [d.strip() for d in args.datasets.split(",")]

    # Load and normalize each dataset
    all_examples = []
    for name in selected:
        if name not in DATASETS:
            print(f"⚠️  Unknown dataset: {name}, skipping")
            continue

        cfg = DATASETS[name]
        print(f"\nLoading {name}: {cfg['hf_id']}")
        ds = load_dataset(cfg["hf_id"], split="train")
        print(f"  Raw examples: {len(ds)}")

        # Balance: shuffle first, then cap per-dataset
        ds = ds.shuffle(seed=42)
        cap = args.limit or args.limit_per_dataset
        if cap and len(ds) > cap:
            ds = ds.select(range(cap))
            print(f"  Capped to: {len(ds)} (balanced sampling)")

        # Normalize fields
        normalized = ds.map(
            lambda ex: normalize_example(ex, cfg),
            remove_columns=ds.column_names,
        )

        # Filter empty entries
        normalized = normalized.filter(
            lambda ex: bool(ex["question"].strip()) and bool(ex["sql"].strip())
        )
        print(f"  After filtering: {len(normalized)}")
        all_examples.append(normalized)

    # Combine all datasets
    combined = concatenate_datasets(all_examples)
    print(f"\n{'='*60}")
    print(f"Combined dataset: {len(combined)} examples")
    print(f"{'='*60}")

    # Shuffle and split
    combined = combined.shuffle(seed=42)
    split = combined.train_test_split(test_size=args.val_ratio, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]
    print(f"  Train: {len(train_ds)}")
    print(f"  Validation: {len(val_ds)}")

    # Convert to ChatML
    print(f"\nFormatting conversations...")
    train_processed = train_ds.map(build_conversation, remove_columns=train_ds.column_names)
    val_processed = val_ds.map(build_conversation, remove_columns=val_ds.column_names)

    if args.preview:
        print("\n" + "=" * 80)
        print("PREVIEW: First 3 formatted conversations")
        print("=" * 80)
        for i in range(min(3, len(train_processed))):
            conv = train_processed[i]["conversations"]
            print(f"\n--- Example {i + 1} ---")
            for msg in conv:
                role = msg["role"]
                content = msg["content"][:500]
                print(f"[{role}]: {content}")
        return

    # Save
    train_path = output_dir / "train"
    val_path = output_dir / "validation"
    train_processed.save_to_disk(str(train_path))
    val_processed.save_to_disk(str(val_path))
    print(f"  Saved train ({len(train_processed)}) to {train_path}")
    print(f"  Saved validation ({len(val_processed)}) to {val_path}")

    # Save sample
    sample_path = output_dir / "sample.json"
    sample_data = [train_processed[i]["conversations"] for i in range(min(5, len(train_processed)))]
    with open(sample_path, "w") as f:
        json.dump(sample_data, f, indent=2)
    print(f"  Saved sample to {sample_path}")

    # Save metadata
    meta = {
        "datasets": selected,
        "total_train": len(train_processed),
        "total_val": len(val_processed),
        "val_ratio": args.val_ratio,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n✅ Dataset preparation complete!")


if __name__ == "__main__":
    main()
