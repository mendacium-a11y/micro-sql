# MicroSQL – Complete Project Guide

## Table of Contents

1. [What Is This Project?](#what-is-this-project)
2. [Project Structure](#project-structure)
3. [Every File Explained](#every-file-explained)
4. [Complete Workflow (From Scratch)](#complete-workflow-from-scratch)
5. [How the Training Actually Works](#how-the-training-actually-works)
6. [How the Self-Correction Works](#how-the-self-correction-works)
7. [All Available Commands](#all-available-commands)
8. [Troubleshooting](#troubleshooting)

---

## What Is This Project?

MicroSQL is a fine-tuned language model that does **one thing**: converts English questions into SQL queries.

```
Input:  "Show me users who signed up last week"
Output: SELECT * FROM users WHERE signup_date >= DATE('now', '-7 days');
```

It uses **Qwen 2.5 1.5B** (a small 1.5 billion parameter model) fine-tuned with **QLoRA** (4-bit quantization + LoRA adapters) so it fits on your RTX 3050's 6 GB VRAM.

### Key concepts:

| Concept | What it means |
|---|---|
| **QLoRA** | Loads model weights in 4-bit precision to save VRAM, then trains small adapter layers on top |
| **LoRA** | Instead of training all 1.5B parameters, we train ~10M adapter parameters (~0.6% of the model) |
| **Unsloth** | Library that makes training 2x faster and uses 60% less VRAM via custom CUDA kernels |
| **SFTTrainer** | Supervised Fine-Tuning trainer from the `trl` library — feeds (prompt, response) pairs to the model |
| **ChatML** | The conversation format Qwen uses: `<\|im_start\|>role\ncontent<\|im_end\|>` |
| **Spider** | A benchmark dataset of ~10,000 (question → SQL) pairs across 200 databases |
| **Self-correction** | If the generated SQL fails to execute, the error message is fed back into the model to fix it |

---

## Project Structure

```
LLM_SQL/
├── config.py                        # ⚙️  All settings in one place
├── requirements.txt                 # 📦 Python dependencies
├── README.md                        # 📖 Quick start
├── GUIDE.md                         # 📘 This file
├── .gitignore                       # 🚫 Files to exclude from git
│
├── data/                            # 📊 Dataset preparation
│   ├── __init__.py
│   ├── prepare_dataset.py           # Downloads + formats Spider dataset
│   └── schema_utils.py              # Extracts CREATE TABLE DDL from databases
│
├── train/                           # 🏋️ Model training
│   ├── __init__.py
│   ├── train_qlora.py               # The main fine-tuning script
│   └── merge_adapter.py             # Merges LoRA weights into base model
│
├── eval/                            # 📏 Evaluation
│   ├── __init__.py
│   ├── evaluate.py                  # Execution-accuracy test harness
│   └── spider_dbs/                  # (created later) SQLite databases for testing
│
├── serve/                           # 🚀 API server
│   ├── __init__.py
│   ├── app.py                       # FastAPI application
│   ├── inference.py                 # Model loading + SQL generation
│   └── self_correct.py              # Self-correction loop
│
├── scripts/                         # 🔧 Utility scripts
│   ├── __init__.py
│   └── download_spider_dbs.py       # Downloads Spider's SQLite databases
│
└── outputs/                         # (created during training)
    ├── adapter/                     # LoRA adapter weights
    └── merged/                      # Full merged model
```

---

## Every File Explained

### `config.py`
**The control center.** Every setting lives here — model name, LoRA rank, learning rate, paths, prompt templates. If you want to change anything about training or serving, edit this file.

Key settings you might want to tweak:

| Setting | Default | When to change |
|---|---|---|
| `LORA_R` | `16` | Lower (8) = less VRAM, less capacity. Higher (32) = more capacity, more VRAM |
| `NUM_TRAIN_EPOCHS` | `3` | Reduce to `1` for a quick test |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `2` | Reduce to `1` if you get OOM errors |
| `LEARNING_RATE` | `2e-4` | Standard for QLoRA, rarely needs changing |
| `SELF_CORRECT_MAX_RETRIES` | `3` | How many times the API retries failed SQL |

It also contains two prompt template functions:
- `format_prompt()` — builds the user message from question + schema
- `format_correction_prompt()` — builds the error-feedback prompt for self-correction

---

### `data/prepare_dataset.py`
**Downloads the Spider dataset and formats it for training.**

What it does step by step:
1. Downloads `richardr1126/spider-natsql-dataset` from HuggingFace
2. For each example, wraps the question + schema + SQL into a ChatML conversation:
   ```
   System: "You are MicroSQL, a specialized SQL assistant..."
   User:   "### Database Schema:\nCREATE TABLE users (...);\n\n### Question:\nHow many users?\n\n### SQL:\n"
   Assistant: "SELECT COUNT(*) FROM users;"
   ```
3. Saves the formatted dataset to `data/processed/train/` and `data/processed/validation/`
4. Also saves a `sample.json` you can inspect

**Commands:**
```bash
# Full dataset preparation
python3 -m data.prepare_dataset

# Preview 5 examples without saving (good for checking format)
python3 -m data.prepare_dataset --preview --limit 5

# Process only 100 examples (for quick testing)
python3 -m data.prepare_dataset --limit 100
```

---

### `data/schema_utils.py`
**Extracts CREATE TABLE DDL from databases.**

Two methods:
- `get_schema_from_sqlite(db_path)` — reads a `.sqlite` file directly and pulls out all `CREATE TABLE` statements
- `get_schema_from_tables_json(path, db_id)` — reconstructs DDL from Spider's `tables.json` metadata file

Used by the evaluation harness and can be run standalone:
```bash
python3 -m data.schema_utils /path/to/some/database.sqlite
```

---

### `train/train_qlora.py`
**The main training script.** This is where the fine-tuning happens.

What it does step by step:
1. Loads `Qwen 2.5 1.5B Instruct` in 4-bit quantization via Unsloth
2. Adds LoRA adapters to the attention + MLP layers (~10M trainable params out of 1.5B)
3. Loads the prepared dataset from `data/processed/train/`
4. Applies the ChatML template and enables "train on responses only" (so the model only learns to generate SQL, not repeat prompts)
5. Trains using `SFTTrainer` with gradient accumulation (effective batch size = 8)
6. Saves the LoRA adapter to `outputs/adapter/`

**Commands:**
```bash
# Dry run — loads model, runs 1 training step, exits
# Use this FIRST to verify everything works
python3 -m train.train_qlora --dry-run

# Full training (~1-2 hours on RTX 3050)
python3 -m train.train_qlora

# Resume from a checkpoint
python3 -m train.train_qlora --resume outputs/checkpoint-100

# Train for a specific number of steps instead of epochs
python3 -m train.train_qlora --max-steps 500

# With Weights & Biases logging
python3 -m train.train_qlora --wandb
```

**Expected output during training:**
```
MicroSQL – QLoRA Fine-Tuning
Base model:  unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit
LoRA rank:   16
Trainable: 10,567,680 / 1,543,714,816 (0.68%)
GPU memory: 2.31 GB allocated, 2.50 GB reserved

Step  10 | Loss: 1.543 | LR: 0.000180
Step  20 | Loss: 0.892 | LR: 0.000160
...
Training complete! Loss: 0.412
Adapter saved to outputs/adapter
Peak GPU memory: 5.12 GB
```

---

### `train/merge_adapter.py`
**Merges LoRA adapter weights into the base model** to create a standalone model for faster inference (no PEFT overhead).

**Commands:**
```bash
# Standard merge (16-bit model)
python3 -m train.merge_adapter

# Also export as GGUF for Ollama
python3 -m train.merge_adapter --save-gguf

# Custom quantization for GGUF
python3 -m train.merge_adapter --save-gguf --gguf-quant q8_0
```

---

### `eval/evaluate.py`
**The evaluation harness.** This is what makes the project serious — it doesn't just compare SQL strings, it actually **runs** the SQL.

What it does:
1. Loads the fine-tuned model
2. For each example in Spider's validation set:
   - Generates SQL from the question + schema
   - Executes the generated SQL against the real SQLite database
   - Executes the gold (correct) SQL against the same database
   - Compares the **result sets** (rows returned), ignoring order
3. Reports three metrics:
   - **Execution Accuracy** — % where result sets match (the real metric)
   - **Valid SQL Rate** — % of generated SQL that runs without error
   - **Exact Match** — % where SQL string matches gold exactly (bonus)

**Commands:**
```bash
# Evaluate on 50 examples (quick check)
python3 -m eval.evaluate --limit 50

# Full evaluation (needs Spider DBs downloaded)
python3 -m eval.evaluate

# Skip execution (just generate SQL, measure exact match)
python3 -m eval.evaluate --skip-execution --limit 100

# Save detailed results to a file
python3 -m eval.evaluate --limit 50 --output my_results.json

# Use a specific model path
python3 -m eval.evaluate --model-path outputs/merged
```

---

### `serve/app.py`
**The FastAPI web server.** Exposes the model as an HTTP API.

Two endpoints:
- `GET /health` — returns model status
- `POST /query` — takes a question + schema, returns SQL (with optional self-correction)

**Commands:**
```bash
# Start the server
python3 -m serve.app
# API available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

**Example API call:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many students are there?",
    "db_schema": "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, grade INTEGER);"
  }'
```

**Response:**
```json
{
  "sql": "SELECT COUNT(*) FROM students;",
  "success": true,
  "attempts": 1,
  "execution_results": null,
  "errors": [],
  "sql_history": ["SELECT COUNT(*) FROM students;"],
  "generation_time_s": 0.342
}
```

**With self-correction** (provide a `db_path`):
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many students are there?",
    "db_schema": "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, grade INTEGER);",
    "db_path": "/path/to/school.sqlite",
    "self_correct": true
  }'
```

If the SQL fails, the response will show `attempts > 1` and all SQL versions in `sql_history`.

---

### `serve/inference.py`
**Model loading and generation logic.** Used by both the API server and the evaluation harness.

Key functions:
- `load_model()` — loads the model once (singleton), auto-detects merged vs adapter
- `generate_sql(question, schema)` — generates SQL from natural language
- `generate_corrected_sql(question, schema, failed_sql, error)` — generates corrected SQL given a previous error

Not run directly — imported by `serve/app.py` and `serve/self_correct.py`.

---

### `serve/self_correct.py`
**The self-correction loop.** This is the "non-vanilla" feature.

Flow:
```
1. Generate SQL
2. Execute it against the provided database
3. If it works → return result
4. If it fails →
   a. Take the error message
   b. Build a new prompt: "This SQL failed with error X. Fix it."
   c. Feed it back to the model
   d. Get corrected SQL
   e. Go to step 2
5. Repeat up to 3 times (configurable)
```

Not run directly — used by `serve/app.py` when `self_correct: true` is set.

---

### `scripts/download_spider_dbs.py`
**Downloads Spider's SQLite databases** needed for the evaluation harness.

**Commands:**
```bash
# Download just tables.json (small, ~200KB)
python3 -m scripts.download_spider_dbs --tables-only

# Download all SQLite databases (~100MB)
python3 -m scripts.download_spider_dbs
```

---

## Complete Workflow (From Scratch)

Here's the exact sequence to go from zero to a running API:

### Phase 1: Setup (~5 minutes)

```bash
cd /home/saksham/Coding/personal/LLM_SQL

# Install all Python dependencies
# (PyTorch 2.8.0+cu128 is already installed on your system)
pip3 install -r requirements.txt
```

### Phase 2: Prepare Data (~2 minutes)

```bash
# This downloads the Spider dataset from HuggingFace
# and formats it into ChatML conversations
python3 -m data.prepare_dataset
```

**What happens:** Downloads ~10,000 (question → SQL) pairs, wraps each one in:
```
System: You are MicroSQL...
User: Schema + Question
Assistant: SQL answer
```
Saves to `data/processed/train/` and `data/processed/validation/`.

### Phase 3: Validate Setup (~3 minutes)

```bash
# Loads the model, runs 1 training step, and exits
# This confirms your GPU, CUDA, and all libraries work
python3 -m train.train_qlora --dry-run
```

**What to look for:**
- Model loads without errors
- "1 training step completed"
- Peak GPU memory stays under 6 GB
- No CUDA out-of-memory errors

### Phase 4: Train (~1-2 hours)

```bash
# Full fine-tuning — will take 1-2 hours on your RTX 3050
python3 -m train.train_qlora
```

**What happens:**
- Model trains on all ~7,000 Spider training examples
- Runs for 3 epochs (sees each example 3 times)
- Loss should decrease from ~1.5 → ~0.3-0.5
- Saves LoRA adapter to `outputs/adapter/`
- Saves checkpoints every 50 steps to `outputs/`

**You can monitor GPU usage in another terminal:**
```bash
watch -n 1 nvidia-smi
```

### Phase 5: Merge Model (~2 minutes)

```bash
# Merges the LoRA adapter into the base model
# Creates a standalone model in outputs/merged/
python3 -m train.merge_adapter
```

### Phase 6: Evaluate (~10-30 minutes)

```bash
# Download Spider databases for execution testing
python3 -m scripts.download_spider_dbs

# Run evaluation on 50 examples
python3 -m eval.evaluate --limit 50
```

**Expected output:**
```
EVALUATION REPORT
  Total examples:       50
  Execution Accuracy:   65-75%   (this is good for a 1.5B model!)
  Valid SQL Rate:        85-90%
  Exact Match:           30-40%
```

### Phase 7: Serve (~instant)

```bash
# Start the API server
python3 -m serve.app
```

Open http://localhost:8000/docs in your browser for the interactive Swagger UI. Try sending queries!

---

## How the Training Actually Works

```
┌──────────────────────────────────────────────────────────┐
│  Qwen 2.5 1.5B (frozen, loaded in 4-bit)                │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                 │
│  │ Attention │ │ Attention │ │   MLP    │  ... (28 layers)│
│  │  q,k,v,o │ │  q,k,v,o │ │gate,up,dn│                 │
│  │  + LoRA ← │ │  + LoRA ← │ │ + LoRA ← │  ← trainable   │
│  └──────────┘ └──────────┘ └──────────┘                 │
│                                                          │
│  Total: 1.5B params (frozen) + ~10M LoRA params (trained)│
└──────────────────────────────────────────────────────────┘
```

- The base model weights **never change** — they stay in 4-bit precision
- Only the small LoRA adapter matrices (rank 16) are trained
- This means training uses ~3-5 GB VRAM instead of 12+ GB
- After training, we **merge** the LoRA weights back into the base model

---

## How the Self-Correction Works

```
User: "Show me students with grade > 90"
Schema: CREATE TABLE students (id INT, name TEXT, grade INT);
         │
         ▼
┌─── Attempt 1 ───────────────────────────────┐
│ Generated: SELECT * FROM student WHERE grd > 90;  │
│ Execute → ERROR: no such table: student      │
└──────────────────────────────────────────────┘
         │
         ▼ (feed error back)
┌─── Attempt 2 ───────────────────────────────┐
│ Prompt: "Your SQL failed: no such table:     │
│          student. Fix it."                   │
│ Generated: SELECT * FROM students WHERE grade > 90; │
│ Execute → SUCCESS ✅ Returns 3 rows          │
└──────────────────────────────────────────────┘
```

The API response includes full metadata:
```json
{
  "sql": "SELECT * FROM students WHERE grade > 90;",
  "success": true,
  "attempts": 2,
  "errors": ["Attempt 1: no such table: student"],
  "sql_history": [
    "SELECT * FROM student WHERE grd > 90;",
    "SELECT * FROM students WHERE grade > 90;"
  ]
}
```

---

## All Available Commands

| Command | What it does | Time |
|---|---|---|
| `python3 -m data.prepare_dataset` | Download + format Spider dataset | ~2 min |
| `python3 -m data.prepare_dataset --preview --limit 5` | Preview formatted examples | ~30 sec |
| `python3 -m data.prepare_dataset --limit 100` | Prepare only 100 examples | ~30 sec |
| `python3 -m scripts.download_spider_dbs` | Download Spider SQLite DBs | ~5 min |
| `python3 -m scripts.download_spider_dbs --tables-only` | Download only tables.json | ~5 sec |
| `python3 -m train.train_qlora --dry-run` | Validate setup (1 step) | ~3 min |
| `python3 -m train.train_qlora` | Full fine-tuning | ~1-2 hr |
| `python3 -m train.train_qlora --max-steps 100` | Train for 100 steps only | ~10 min |
| `python3 -m train.train_qlora --wandb` | Train with W&B logging | ~1-2 hr |
| `python3 -m train.merge_adapter` | Merge LoRA into base model | ~2 min |
| `python3 -m train.merge_adapter --save-gguf` | Also export GGUF for Ollama | ~5 min |
| `python3 -m eval.evaluate --limit 50` | Evaluate on 50 examples | ~10 min |
| `python3 -m eval.evaluate --skip-execution` | Evaluate without running SQL | ~5 min |
| `python3 -m serve.app` | Start FastAPI server | instant |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| **CUDA out of memory** | Reduce `PER_DEVICE_TRAIN_BATCH_SIZE` to `1` in `config.py` |
| **`unsloth` import error** | `pip3 install unsloth` — if that fails: `pip3 install "unsloth @ git+https://github.com/unslothai/unsloth.git"` |
| **Dataset not found** | Run `python3 -m data.prepare_dataset` first |
| **Model not found (eval/serve)** | Run training first, then `python3 -m train.merge_adapter` |
| **Spider DBs not found (eval)** | Run `python3 -m scripts.download_spider_dbs` |
| **Slow training** | Make sure you're using Unsloth (not plain transformers). Check `nvidia-smi` to confirm GPU is being used |
| **Low accuracy** | Train for more epochs, or try `LORA_R = 32` in `config.py` |
