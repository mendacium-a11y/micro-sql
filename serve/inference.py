"""
MicroSQL – Model inference logic.
Loads the fine-tuned model and generates SQL from natural language.
"""

import sys
import torch
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADAPTER_DIR,
    BASE_MODEL,
    DTYPE,
    LOAD_IN_4BIT,
    MAX_SEQ_LENGTH,
    MERGED_DIR,
    SYSTEM_PROMPT,
    format_prompt,
)

# Global model state (loaded once at startup)
_model = None
_tokenizer = None
_lock = Lock()


def get_model_path() -> str:
    """Auto-detect the best available model path."""
    if MERGED_DIR.exists() and any(MERGED_DIR.iterdir()):
        return str(MERGED_DIR)
    if ADAPTER_DIR.exists() and any(ADAPTER_DIR.iterdir()):
        return str(ADAPTER_DIR)
    # Fall back to base model (no fine-tuning)
    return BASE_MODEL


def load_model(model_path: str | None = None):
    """Load the model (idempotent – only loads once)."""
    global _model, _tokenizer

    with _lock:
        if _model is not None:
            return _model, _tokenizer

        if model_path is None:
            model_path = get_model_path()

        print(f"Loading model from: {model_path}")

        from unsloth import FastLanguageModel

        _model, _tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=DTYPE,
            load_in_4bit=LOAD_IN_4BIT,
        )
        FastLanguageModel.for_inference(_model)

        from unsloth.chat_templates import get_chat_template
        _tokenizer = get_chat_template(_tokenizer, chat_template="qwen-2.5")

        print(f"✅ Model loaded and ready for inference")
        return _model, _tokenizer


def generate_sql(
    question: str,
    schema: str,
    max_new_tokens: int = 256,
    temperature: float = 0.1,
    top_p: float = 0.95,
) -> str:
    """
    Generate SQL from a natural language question and database schema.

    Args:
        question: Natural language question
        schema: CREATE TABLE DDL statements
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (lower = more deterministic)
        top_p: Nucleus sampling threshold

    Returns:
        Generated SQL query string
    """
    model, tokenizer = load_model()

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

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            use_cache=True,
        )

    # Decode only generated tokens
    response = tokenizer.decode(
        output[0][input_ids.shape[-1]:],
        skip_special_tokens=True,
    ).strip()

    # Free GPU memory
    del input_ids, output
    torch.cuda.empty_cache()

    # Clean up markdown fencing if present
    response = _clean_sql(response)

    return response


def generate_corrected_sql(
    question: str,
    schema: str,
    failed_sql: str,
    error: str,
    max_new_tokens: int = 256,
    temperature: float = 0.1,
) -> str:
    """
    Generate a corrected SQL query given a previous failure.

    Args:
        question: Original natural language question
        schema: CREATE TABLE DDL statements
        failed_sql: The SQL that failed
        error: The error message from execution
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature

    Returns:
        Corrected SQL query string
    """
    from config import format_correction_prompt

    model, tokenizer = load_model()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_correction_prompt(question, schema, failed_sql, error)},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            do_sample=temperature > 0,
            use_cache=True,
        )

    response = tokenizer.decode(
        output[0][input_ids.shape[-1]:],
        skip_special_tokens=True,
    ).strip()

    # Free GPU memory
    del input_ids, output
    torch.cuda.empty_cache()

    return _clean_sql(response)


def _clean_sql(raw: str) -> str:
    """Remove markdown code fencing and extra whitespace from generated SQL."""
    sql = raw.strip()
    if sql.startswith("```sql"):
        sql = sql[6:]
    elif sql.startswith("```"):
        sql = sql[3:]
    if sql.endswith("```"):
        sql = sql[:-3]
    # Take only the first statement if multiple were generated
    sql = sql.strip().split(";")[0].strip()
    if sql and not sql.endswith(";"):
        sql += ";"
    return sql
