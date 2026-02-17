# MicroSQL – Complete Project Guide

## Table of Contents

1. [What Is This Project?](#what-is-this-project)
2. [Project Structure](#project-structure)
3. [Every File Explained](#every-file-explained)
4. [Complete Workflow (From Scratch)](#complete-workflow-from-scratch)
5. [The Analytics Dashboard](#the-analytics-dashboard)
6. [How the Training Actually Works](#how-the-training-actually-works)
7. [How the Self-Correction Works](#how-the-self-correction-works)
8. [API Reference](#api-reference)
9. [All Available Commands](#all-available-commands)
10. [Troubleshooting](#troubleshooting)

---

## What Is This Project?

MicroSQL is two things:

1. **A fine-tuned LLM** that converts English questions into SQL queries
2. **An analytics dashboard** where you upload a database in the browser and query it using natural language

```
Input:  "Show me the top 5 customers by total spending"
Output: SELECT customer_name, SUM(amount) AS total
        FROM orders GROUP BY customer_name ORDER BY total DESC LIMIT 5;
```

It runs locally on a single GPU. The model is **Qwen 2.5 1.5B**, fine-tuned with **QLoRA** (4-bit quantization + LoRA adapters) so it fits on an RTX 3050's 6 GB VRAM.

### Key Concepts

| Concept | What It Means |
|---|---|
| **QLoRA** | Loads model weights in 4-bit precision to save VRAM, trains small adapter layers on top |
| **LoRA** | Instead of training all 1.5B parameters, we train ~18M adapter parameters (~1.2% of the model) |
| **Unsloth** | Library that makes training 2x faster and uses 60% less VRAM via custom CUDA kernels |
| **SFTTrainer** | Supervised Fine-Tuning trainer from `trl` — feeds (prompt, response) pairs to the model |
| **ChatML** | The conversation format Qwen uses: `<\|im_start\|>role\ncontent<\|im_end\|>` |
| **Self-correction** | If generated SQL fails to execute, the error is fed back to the model to fix it |

---

## Project Structure

```
LLM_SQL/
├── config.py                        # ⚙️  all settings in one place
├── requirements.txt                 # 📦 python dependencies
├── README.md                        # 📖 quick start
├── GUIDE.md                         # 📘 this file
├── .gitignore
│
├── data/                            # 📊 dataset preparation
│   ├── __init__.py
│   ├── prepare_dataset.py           # downloads + formats training data
│   └── schema_utils.py              # extracts CREATE TABLE DDL
│
├── train/                           # 🏋️ model training
│   ├── __init__.py
│   ├── train_qlora.py               # QLoRA fine-tuning with Unsloth
│   └── merge_adapter.py             # merges LoRA → standalone model
│
├── eval/                            # 📏 evaluation
│   ├── __init__.py
│   ├── evaluate.py                  # execution-accuracy harness
│   └── spider_dbs/                  # (created later) SQLite databases
│
├── serve/                           # 🚀 web server + dashboard
│   ├── __init__.py
│   ├── app.py                       # FastAPI application
│   ├── inference.py                 # model loading + SQL generation
│   ├── self_correct.py              # self-correction loop
│   ├── db_manager.py                # DB upload, schema extraction, query execution
│   └── static/
│       └── dashboard.html           # analytics dashboard UI
│
├── scripts/
│   ├── __init__.py
│   └── download_spider_dbs.py       # downloads Spider eval databases
│
├── uploads/                         # (created at runtime) uploaded databases
│
└── outputs/                         # (created during training)
    ├── adapter/                     # LoRA adapter weights
    └── merged/                      # full merged model
```

---

## Every File Explained

### `config.py`

The control center. Every setting lives here — model name, LoRA rank, learning rate, paths, prompt templates. Change anything about training or serving by editing this file.

Key settings you might tweak:

| Setting | Default | When to Change |
|---|---|---|
| `LORA_R` | `16` | Lower (8) = less VRAM, less capacity. Higher (32) = more capacity |
| `NUM_TRAIN_EPOCHS` | `3` | Reduce to `1` for a quick test |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `2` | Reduce to `1` if you get OOM errors |
| `LEARNING_RATE` | `2e-4` | Standard for QLoRA, rarely needs changing |
| `SELF_CORRECT_MAX_RETRIES` | `3` | Max times the API retries failed SQL |
| `UPLOAD_DIR` | `uploads/` | Where uploaded databases are stored |

Also contains two prompt template functions:
- `format_prompt()` — builds the user message from question + schema
- `format_correction_prompt()` — builds the error-feedback prompt for self-correction

---

### `data/prepare_dataset.py`

Downloads the `b-mc2/sql-create-context` dataset from HuggingFace (78,577 text-to-SQL pairs) and formats it for training.

What it does:
1. Downloads the dataset (question + schema DDL + SQL answer)
2. Splits 90% train / 10% validation
3. Wraps each example in a ChatML conversation:
   ```
   System: "You are MicroSQL, a specialized SQL assistant..."
   User:   "### Database Schema:\nCREATE TABLE users (...);\n\n### Question:\nHow many users?\n\n### SQL:\n"
   Assistant: "SELECT COUNT(*) FROM users;"
   ```
4. Saves to `data/processed/train/` and `data/processed/validation/`

Commands:
```bash
python3 -m data.prepare_dataset                    # full dataset (78K examples)
python3 -m data.prepare_dataset --preview --limit 5  # preview without saving
python3 -m data.prepare_dataset --limit 100          # small test subset
```

---

### `data/schema_utils.py`

Extracts CREATE TABLE DDL from databases. Two methods:
- `get_schema_from_sqlite(db_path)` — reads a `.sqlite` file directly via `sqlite_master`
- `get_schema_from_tables_json(path, db_id)` — reconstructs DDL from Spider's metadata

Can be run standalone:
```bash
python3 -m data.schema_utils /path/to/database.sqlite
```

---

### `train/train_qlora.py`

The main training script. Fine-tunes Qwen 2.5 1.5B using QLoRA + Unsloth.

What it does:
1. Loads model in 4-bit via Unsloth
2. Adds LoRA adapters to all attention + MLP layers (~18M trainable params)
3. Loads prepared dataset, applies ChatML template
4. Enables "train on responses only" — model only learns to generate SQL, not repeat prompts
5. Trains with SFTTrainer, saves adapter to `outputs/adapter/`

Commands:
```bash
python3 -m train.train_qlora --dry-run              # verify GPU + model loading (1 step)
python3 -m train.train_qlora                        # full training (3 epochs)
python3 -m train.train_qlora --max-steps 6190       # ~70% of dataset (~2 hours)
python3 -m train.train_qlora --max-steps 1000       # quick training (~20 min)
python3 -m train.train_qlora --resume outputs/checkpoint-100  # resume from checkpoint
python3 -m train.train_qlora --wandb                # with Weights & Biases logging
```

---

### `train/merge_adapter.py`

Merges LoRA adapter weights into the base model to create a standalone model for serving (no PEFT overhead at inference time).

Commands:
```bash
python3 -m train.merge_adapter                           # standard merge (bf16)
python3 -m train.merge_adapter --save-gguf               # also export GGUF for Ollama
python3 -m train.merge_adapter --save-gguf --gguf-quant q8_0  # custom quantization
```

---

### `eval/evaluate.py`

Execution-accuracy evaluation harness. Doesn't just compare SQL strings — it actually **runs** the generated SQL against real SQLite databases and compares result sets.

What it does:
1. Loads the fine-tuned model
2. For each validation example: generates SQL → executes on SQLite → compares result sets with gold SQL
3. Reports: **Execution Accuracy** (the real metric), **Valid SQL Rate**, and **Exact Match**

Commands:
```bash
python3 -m eval.evaluate --limit 50                # quick eval (50 examples)
python3 -m eval.evaluate                           # full evaluation
python3 -m eval.evaluate --skip-execution --limit 100  # just string matching
python3 -m eval.evaluate --output results.json     # save detailed results
python3 -m eval.evaluate --model-path outputs/merged   # specific model path
```

---

### `serve/app.py`

FastAPI application serving both the REST API and the web dashboard. This is the main entry point.

Endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Analytics dashboard UI |
| `POST` | `/connect` | Upload SQLite DB file, returns `db_id` + extracted schema |
| `POST` | `/ask` | NL question + `db_id` → generates SQL → executes → returns results |
| `GET` | `/schema/{db_id}` | Get schema for a connected database |
| `POST` | `/query` | Direct SQL generation (provide your own schema, no DB upload needed) |
| `GET` | `/health` | Model status check |

Start:
```bash
python3 -m serve.app
# Dashboard:   http://localhost:8000
# API docs:    http://localhost:8000/docs
```

---

### `serve/db_manager.py`

Handles the database lifecycle for the dashboard. When a user uploads a SQLite file:

1. **`connect_database()`** — copies the file to `uploads/`, extracts schema, assigns a `db_id`
2. **`_extract_schema()`** — uses `PRAGMA table_info()` and `sqlite_master` to build DDL and table metadata (columns, types, PKs, row counts)
3. **`execute_query()`** — runs SQL against the database in **read-only mode** (`PRAGMA query_only = ON`), with a timeout
4. **`get_database()`** / **`list_databases()`** — look up connected databases by ID

Not run directly — imported by `serve/app.py`.

---

### `serve/inference.py`

Model loading and SQL generation. Singleton pattern — model loads once, reused for all requests.

Key functions:
- `load_model()` — loads model (auto-detects merged vs adapter)
- `generate_sql(question, schema)` — generates SQL from natural language
- `generate_corrected_sql(question, schema, failed_sql, error)` — generates corrected SQL given a previous failure

Imported by `serve/app.py` and `serve/self_correct.py`.

---

### `serve/self_correct.py`

The self-correction loop. This is the differentiating feature.

Flow:
```
1. Generate SQL
2. Execute against the database
3. Success? → return result
4. Failed? →
   a. Take the error message (e.g. "no such table: student")
   b. Build a correction prompt: "This SQL failed with error X. Fix it."
   c. Feed back to model → get corrected SQL
   d. Go to step 2
5. Repeat up to 3 times (configurable via SELF_CORRECT_MAX_RETRIES)
```

The `/ask` endpoint uses self-correction by default. The response includes `attempts`, `errors`, and `sql_history` showing the full correction trail.

---

### `serve/static/dashboard.html`

Single-page analytics dashboard. Pure HTML/CSS/JS, no build step.

Features:
- **Database upload**: drag-and-drop or file picker for `.sqlite`/`.db` files
- **Schema viewer**: sidebar with expandable table tree showing columns, types, PKs, row counts
- **Query bar**: text input with Enter-to-submit
- **Results table**: full HTML table with sticky headers, scrollable, handles NULLs
- **Auto-charts**: numeric results render as bar/line charts via Chart.js CDN
- **Query history**: click past queries to re-run them
- **Self-correction indicators**: shows attempt count and error trail when auto-correction kicks in
- **Dark theme**: designed with a modern dark palette, Inter font, glassmorphism accents

---

### `scripts/download_spider_dbs.py`

Downloads Spider's SQLite databases needed for evaluation.

```bash
python3 -m scripts.download_spider_dbs              # all databases (~100MB)
python3 -m scripts.download_spider_dbs --tables-only  # just tables.json (~200KB)
```

---

## Complete Workflow (From Scratch)

### Phase 1: Setup (~5 minutes)

```bash
cd /home/saksham/Coding/personal/LLM_SQL
pip3 install -r requirements.txt
```

### Phase 2: Prepare Data (~2 minutes)

```bash
python3 -m data.prepare_dataset
```

Downloads 78K (question → SQL) pairs from HuggingFace, splits 90/10 train/validation, formats into ChatML conversations. Saves to `data/processed/`.

### Phase 3: Validate Setup (~3 minutes)

```bash
python3 -m train.train_qlora --dry-run
```

Loads the model, runs 1 training step, and exits. Confirms GPU, CUDA, and all libraries work. Look for:
- Model loads without errors
- "1 training step completed"
- Peak GPU memory under 6 GB

### Phase 4: Train (~2 hours)

```bash
# 70% of dataset — good balance of quality vs time
python3 -m train.train_qlora --max-steps 6190
```

Loss should drop from ~0.3 to ~0.02-0.04 over the run. Adapter saves to `outputs/adapter/`. You can monitor GPU usage with `watch -n 1 nvidia-smi`.

### Phase 5: Merge Model (~2 minutes)

```bash
python3 -m train.merge_adapter
```

Creates a standalone model in `outputs/merged/` — no PEFT needed at inference.

### Phase 6: Evaluate (optional, ~10-30 minutes)

```bash
python3 -m scripts.download_spider_dbs
python3 -m eval.evaluate --limit 50
```

Expected for a 1.5B model: 65-75% execution accuracy, 85-90% valid SQL rate.

### Phase 7: Launch Dashboard

```bash
python3 -m serve.app
```

Open `http://localhost:8000` in your browser. Upload a SQLite database and start asking questions.

---

## The Analytics Dashboard

### How It Works

```
Browser                              Server
  │                                     │
  │──── POST /connect (upload .db) ────→│  copies to uploads/, extracts schema
  │←─── { db_id, tables, schema } ─────│
  │                                     │
  │──── POST /ask { db_id, question } ─→│  builds prompt with schema
  │                                     │  model generates SQL
  │                                     │  executes SQL on DB (read-only)
  │                                     │  auto-corrects if it fails
  │←─── { sql, results, chart_data } ──│
  │                                     │
  │  render table + chart               │
```

### Schema Extraction

When you upload a database, `db_manager.py` reads it using:
- `sqlite_master` — gets all `CREATE TABLE` statements
- `PRAGMA table_info()` — gets column names, types, and primary keys
- `SELECT COUNT(*)` — gets row counts for each table

This schema is:
1. Displayed in the sidebar for you to browse
2. Sent to the model as part of the prompt, so it knows your table structure

### Query Execution Safety

All queries run in **read-only mode** (`PRAGMA query_only = ON`). The system cannot modify your database. Queries also have a 10-second timeout to prevent long-running accidents.

### Auto-Charting

When results have:
- At least 2 columns (one label, one numeric)
- Between 2 and 50 rows
- Numeric values in the second column

A Chart.js bar or line chart is automatically rendered below the table.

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
│  Total: 1.5B params (frozen) + ~18M LoRA params (trained)│
└──────────────────────────────────────────────────────────┘
```

- Base model weights **never change** — they stay in 4-bit precision
- Only small LoRA adapter matrices (rank 16) are trained
- Training uses ~3-5 GB VRAM instead of 12+ GB
- "Train on responses only" — the model only learns to produce SQL, not repeat the prompt
- After training, LoRA weights merge back into the base model for fast inference

---

## How the Self-Correction Works

```
User: "Show me students with grade > 90"
Schema: CREATE TABLE students (id INT, name TEXT, grade INT);
         │
         ▼
┌─── Attempt 1 ──────────────────────────────────┐
│ Generated: SELECT * FROM student WHERE grd > 90 │
│ Execute → ERROR: no such table: student         │
└─────────────────────────────────────────────────┘
         │
         ▼ (feed error back to model)
┌─── Attempt 2 ──────────────────────────────────┐
│ Prompt: "Your SQL failed: no such table:        │
│          student. Fix it."                      │
│ Generated: SELECT * FROM students WHERE grade > 90 │
│ Execute → SUCCESS ✅ Returns 3 rows              │
└─────────────────────────────────────────────────┘
```

The API response includes the full trail:
```json
{
  "sql": "SELECT * FROM students WHERE grade > 90",
  "success": true,
  "attempts": 2,
  "errors": ["Attempt 1: no such table: student"],
  "sql_history": [
    "SELECT * FROM student WHERE grd > 90",
    "SELECT * FROM students WHERE grade > 90"
  ]
}
```

In the dashboard, self-corrections show a warning badge with the error history so you can see what was fixed.

---

## API Reference

### `POST /connect`

Upload a SQLite database.

```bash
curl -X POST http://localhost:8000/connect \
  -F "file=@mydata.sqlite"
```

Response:
```json
{
  "db_id": "a1b2c3d4e5f6",
  "name": "mydata.sqlite",
  "schema_ddl": "CREATE TABLE users (...); ...",
  "tables": [
    {
      "name": "users",
      "columns": [
        {"name": "id", "type": "INTEGER", "primary_key": true},
        {"name": "name", "type": "TEXT", "primary_key": false}
      ],
      "row_count": 1500
    }
  ]
}
```

### `POST /ask`

Ask a question about a connected database.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"db_id": "a1b2c3d4e5f6", "question": "How many users are there?"}'
```

Response:
```json
{
  "sql": "SELECT COUNT(*) FROM users",
  "success": true,
  "attempts": 1,
  "execution": {
    "success": true,
    "columns": ["COUNT(*)"],
    "rows": [{"COUNT(*)": 1500}],
    "row_count": 1
  },
  "errors": [],
  "sql_history": ["SELECT COUNT(*) FROM users"],
  "generation_time_s": 0.342
}
```

### `POST /query`

Direct SQL generation (provide your own schema, no DB upload).

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many students are there?",
    "db_schema": "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT);",
    "db_path": "/path/to/school.sqlite",
    "self_correct": true
  }'
```

---

## All Available Commands

| Command | What It Does | Time |
|---|---|---|
| `python3 -m data.prepare_dataset` | Download + format training data (78K pairs) | ~2 min |
| `python3 -m data.prepare_dataset --preview --limit 5` | Preview formatted examples | ~30 sec |
| `python3 -m data.prepare_dataset --limit 100` | Prepare small subset | ~30 sec |
| `python3 -m scripts.download_spider_dbs` | Download Spider SQLite DBs for eval | ~5 min |
| `python3 -m train.train_qlora --dry-run` | Validate GPU setup (1 step) | ~3 min |
| `python3 -m train.train_qlora` | Full fine-tuning (3 epochs) | ~9 hr |
| `python3 -m train.train_qlora --max-steps 6190` | 70% of dataset | ~2 hr |
| `python3 -m train.train_qlora --max-steps 1000` | Quick training | ~20 min |
| `python3 -m train.train_qlora --wandb` | Train with W&B logging | varies |
| `python3 -m train.merge_adapter` | Merge LoRA into base model | ~2 min |
| `python3 -m train.merge_adapter --save-gguf` | Also export GGUF for Ollama | ~5 min |
| `python3 -m eval.evaluate --limit 50` | Evaluate on 50 examples | ~10 min |
| `python3 -m eval.evaluate --skip-execution` | String-match eval only | ~5 min |
| `python3 -m serve.app` | Launch dashboard + API | instant |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| **CUDA out of memory** | Reduce `PER_DEVICE_TRAIN_BATCH_SIZE` to `1` in `config.py` |
| **`unsloth` import error** | `pip3 install unsloth` — if that fails: `pip3 install "unsloth @ git+https://github.com/unslothai/unsloth.git"` |
| **Dataset not found** | Run `python3 -m data.prepare_dataset` first |
| **Model not found** | Run training first, then `python3 -m train.merge_adapter` |
| **Spider DBs not found** | Run `python3 -m scripts.download_spider_dbs` |
| **Dashboard blank / 404** | Make sure `serve/static/dashboard.html` exists |
| **"Database not found" in /ask** | Upload a DB via `/connect` first and use the returned `db_id` |
| **Slow training** | Verify Unsloth is installed. Check `nvidia-smi` to confirm GPU usage |
| **Low accuracy** | Train longer (more steps/epochs), or try `LORA_R = 32` in `config.py` |
| **SQL always wrong for my DB** | The model was trained on Spider's schema style. Complex schemas with unusual naming may need more specific prompting |
