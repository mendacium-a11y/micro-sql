"""
QLoRA fine-tuning script for MicroSQL using Unsloth.
Trains Qwen 2.5 1.5B on Spider text-to-SQL dataset.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADAPTER_DIR,
    BASE_MODEL,
    BF16,
    DTYPE,
    FP16,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOAD_IN_4BIT,
    LOGGING_STEPS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    LR_SCHEDULER_TYPE,
    MAX_SEQ_LENGTH,
    MAX_STEPS,
    NUM_TRAIN_EPOCHS,
    OPTIM,
    OUTPUT_DIR,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    SAVE_STEPS,
    SEED,
    DATA_DIR,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen 2.5 1.5B for text-to-SQL")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help=f"Max training steps (default: {MAX_STEPS} from config)")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 step and exit")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint dir")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    args = parser.parse_args()

    if args.dry_run:
        args.max_steps = 1

    # ── 1. Load model with Unsloth ────────────────────────────────────────
    print("=" * 60)
    print("MicroSQL – QLoRA Fine-Tuning")
    print("=" * 60)
    print(f"Base model:  {BASE_MODEL}")
    print(f"LoRA rank:   {LORA_R}")
    print(f"4-bit:       {LOAD_IN_4BIT}")
    print(f"Max seq len: {MAX_SEQ_LENGTH}")
    print()

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    print(f"✅ Model loaded: {BASE_MODEL}")

    # ── 2. Add LoRA adapters ──────────────────────────────────────────────
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",  # optimized for long contexts
        random_state=SEED,
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ LoRA adapters added")
    print(f"   Trainable: {trainable_params:,} / {total_params:,} "
          f"({100 * trainable_params / total_params:.2f}%)")

    # ── 3. Load and format dataset ────────────────────────────────────────
    from datasets import load_from_disk
    from unsloth.chat_templates import get_chat_template, standardize_sharegpt

    tokenizer = get_chat_template(
        tokenizer,
        chat_template="qwen-2.5",
    )

    processed_path = DATA_DIR / "processed" / "train"
    if not processed_path.exists():
        print(f"\n⚠️  Processed dataset not found at {processed_path}")
        print("Run: python -m data.prepare_dataset")
        sys.exit(1)

    dataset = load_from_disk(str(processed_path))
    print(f"✅ Dataset loaded: {len(dataset)} examples")

    # Standardize the ShareGPT format
    dataset = standardize_sharegpt(dataset)

    from unsloth.chat_templates import train_on_responses_only

    # Apply chat template
    def apply_template(examples):
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in examples["conversations"]
        ]
        return {"text": texts}

    dataset = dataset.map(apply_template, batched=True)

    # Preview
    print(f"\n--- Sample formatted text ---")
    print(dataset[0]["text"][:500])
    print("...")

    # ── 4. Training ───────────────────────────────────────────────────────
    from trl import SFTTrainer
    from transformers import TrainingArguments

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_steps = args.max_steps
    num_epochs = NUM_TRAIN_EPOCHS if max_steps <= 0 else -1

    report_to = "wandb" if args.wandb else "none"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        warmup_steps=WARMUP_STEPS,
        max_steps=max_steps if max_steps > 0 else -1,
        num_train_epochs=num_epochs if num_epochs > 0 else 1,
        learning_rate=LEARNING_RATE,
        fp16=FP16,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        optim=OPTIM,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        seed=SEED,
        report_to=report_to,
        run_name="microsql-qwen2.5-1.5b-qlora" if args.wandb else None,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,  # more stable for structured generation
        args=training_args,
    )

    # Train on responses only (mask the prompt tokens)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print(f"\n{'=' * 60}")
    print("Starting training...")
    print(f"  Epochs:     {num_epochs if num_epochs > 0 else 'N/A (using max_steps)'}")
    print(f"  Max steps:  {max_steps if max_steps > 0 else 'N/A (using epochs)'}")
    print(f"  Batch size: {PER_DEVICE_TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} = "
          f"{PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS} effective")
    print(f"  LR:         {LEARNING_RATE}")
    print(f"  Output:     {output_dir}")
    print(f"{'=' * 60}\n")

    # Check GPU memory before training
    import torch
    if torch.cuda.is_available():
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        print(f"GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

    trainer_stats = trainer.train(resume_from_checkpoint=args.resume)

    print(f"\n✅ Training complete!")
    print(f"   Loss: {trainer_stats.training_loss:.4f}")
    print(f"   Runtime: {trainer_stats.metrics.get('train_runtime', 0):.1f}s")

    # ── 5. Save adapter ──────────────────────────────────────────────────
    adapter_dir = Path(ADAPTER_DIR)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"\n✅ Adapter saved to {adapter_dir}")

    if torch.cuda.is_available():
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        print(f"   Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    if args.dry_run:
        print("\n🧪 Dry run completed successfully!")


if __name__ == "__main__":
    main()
