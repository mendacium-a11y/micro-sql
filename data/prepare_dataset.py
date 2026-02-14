"""
Prepare text-to-SQL dataset for fine-tuning with Unsloth.
Downloads b-mc2/sql-create-context from HuggingFace and formats into ChatML conversations.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATASET_NAME,
    DATA_DIR,
    SYSTEM_PROMPT,
    format_prompt,
)


def build_conversation(example: dict) -> dict:
    """
    Convert an example into ChatML conversation format.
    Dataset fields: question, context (CREATE TABLE DDL), answer (SQL).
    """
    question = example.get("question", "")
    schema = example.get("context", "")
    sql = example.get("answer", "")

    user_message = format_prompt(question, schema)
    return {
        "conversations": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": sql},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for fine-tuning")
    parser.add_argument("--limit", type=int, default=None, help="Limit examples (for testing)")
    parser.add_argument("--output-dir", type=str, default=str(DATA_DIR / "processed"), help="Output directory")
    parser.add_argument("--preview", action="store_true", help="Print a few examples and exit")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"Loading dataset: {DATASET_NAME}")
    ds = load_dataset(DATASET_NAME, split="train")
    print(f"  Total examples: {len(ds)}")

    # Preview raw fields
    sample = ds[0]
    print(f"  Fields: {list(sample.keys())}")
    print(f"  Sample question: {sample.get('question', '')[:100]}")
    print(f"  Sample schema:   {sample.get('context', '')[:100]}")
    print(f"  Sample SQL:      {sample.get('answer', '')[:100]}")

    # Split into train/validation
    split = ds.train_test_split(test_size=args.val_ratio, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]
    print(f"\n  Train: {len(train_ds)} examples")
    print(f"  Validation: {len(val_ds)} examples")

    if args.limit:
        train_ds = train_ds.select(range(min(args.limit, len(train_ds))))
        val_ds = val_ds.select(range(min(args.limit, len(val_ds))))
        print(f"  (limited to {args.limit} per split)")

    # Map to ChatML format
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

    # Save sample for inspection
    sample_path = output_dir / "sample.json"
    sample_data = [train_processed[i]["conversations"] for i in range(min(5, len(train_processed)))]
    with open(sample_path, "w") as f:
        json.dump(sample_data, f, indent=2)
    print(f"  Saved sample to {sample_path}")

    print("\n✅ Dataset preparation complete!")


if __name__ == "__main__":
    main()
