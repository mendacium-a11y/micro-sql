"""
MicroSQL – Centralized Configuration
All paths, hyperparameters, and model settings in one place.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ADAPTER_DIR = OUTPUT_DIR / "adapter"
MERGED_DIR = OUTPUT_DIR / "merged"
SPIDER_DB_DIR = PROJECT_ROOT / "eval" / "spider_dbs"
UPLOAD_DIR = PROJECT_ROOT / "uploads"

# ── Model ─────────────────────────────────────────────────────────────────
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
DTYPE = None  # auto-detect (float16 for 3050)
LOAD_IN_4BIT = True

# ── LoRA ──────────────────────────────────────────────────────────────────
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ── Training ──────────────────────────────────────────────────────────────
LEARNING_RATE = 2e-4
NUM_TRAIN_EPOCHS = 1
MAX_STEPS = 3000            # Hard cap to prevent multi-hour crashes (~2.5h on 6GB GPU)
PER_DEVICE_TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
WARMUP_STEPS = 50
LOGGING_STEPS = 10
SAVE_STEPS = 100            # Save every 100 steps for easier resume
FP16 = False
BF16 = True   # Unsloth loads Qwen2.5 in bf16 — must match
OPTIM = "adamw_8bit"
LR_SCHEDULER_TYPE = "cosine"  # Cosine decay works better with step cap
SEED = 42
WEIGHT_DECAY = 0.01

# ── Dataset ───────────────────────────────────────────────────────────────
DATASET_NAME = "xu3kev/BIRD-SQL-data-train"          # BIRD-SQL (~9.4K real-world examples)
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"

# ── Serving ───────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
SELF_CORRECT_MAX_RETRIES = 3

# ── Prompt Template ───────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are MicroSQL, a specialized SQL assistant. "
    "Given a database schema and a natural language question, "
    "generate the correct SQL query. Output ONLY the SQL query, nothing else."
)


def format_prompt(question: str, schema: str) -> str:
    """Build the user message for inference/training."""
    return (
        f"### Database Schema:\n{schema}\n\n"
        f"### Question:\n{question}\n\n"
        f"### SQL:\n"
    )


def format_correction_prompt(
    question: str, schema: str, failed_sql: str, error: str
) -> str:
    """Build the correction prompt for the self-correction loop."""
    return (
        f"The SQL query you generated failed with the following error:\n"
        f"```\n{error}\n```\n\n"
        f"### Database Schema:\n{schema}\n\n"
        f"### Original Question:\n{question}\n\n"
        f"### Failed SQL:\n{failed_sql}\n\n"
        f"### Corrected SQL:\n"
    )
