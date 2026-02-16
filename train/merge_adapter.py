"""
Merge LoRA adapter into the base model for faster inference.
Also supports saving as GGUF for Ollama deployment.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADAPTER_DIR,
    BASE_MODEL,
    DTYPE,
    LOAD_IN_4BIT,
    MAX_SEQ_LENGTH,
    MERGED_DIR,
)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument(
        "--adapter-dir", type=str, default=str(ADAPTER_DIR),
        help="Path to saved LoRA adapter"
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(MERGED_DIR),
        help="Path to save merged model"
    )
    parser.add_argument(
        "--save-gguf", action="store_true",
        help="Also save as GGUF (for Ollama)"
    )
    parser.add_argument(
        "--gguf-quant", type=str, default="q4_k_m",
        help="GGUF quantization type (q4_k_m, q8_0, f16, etc.)"
    )
    args = parser.parse_args()

    from unsloth import FastLanguageModel

    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not adapter_dir.exists():
        print(f"❌ Adapter not found at {adapter_dir}")
        print("   Run training first: python -m train.train_qlora")
        sys.exit(1)

    print(f"Loading base model: {BASE_MODEL}")
    print(f"Loading adapter from: {adapter_dir}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    # Save as merged 16-bit model
    print(f"\nSaving merged model to {output_dir}...")
    model.save_pretrained_merged(
        str(output_dir),
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"✅ Merged model saved to {output_dir}")

    # Optionally save as GGUF
    if args.save_gguf:
        gguf_dir = output_dir / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nSaving GGUF ({args.gguf_quant}) to {gguf_dir}...")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=args.gguf_quant,
        )
        print(f"✅ GGUF saved to {gguf_dir}")
        print(f"\n   To use with Ollama:")
        print(f"   1. Create a Modelfile pointing to the GGUF")
        print(f"   2. ollama create microsql -f Modelfile")
        print(f"   3. ollama run microsql")

    print("\n✅ Merge complete!")


if __name__ == "__main__":
    main()
