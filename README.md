# MicroSQL – Natural Language SQL Analytics

A fine-tuned LLM microservice that converts plain English into SQL. Upload any SQLite database, ask questions in natural language, and get results as tables and charts — all through a web dashboard.

## What It Does

```
You:      "What's the total revenue by month this year?"
MicroSQL:  SELECT strftime('%m', order_date) AS month, SUM(amount) AS revenue
           FROM orders WHERE strftime('%Y', order_date) = '2026' GROUP BY month;
```

The model runs locally on a single GPU (tested on RTX 3050, 6 GB VRAM).

## Features

| Feature | Description |
|---|---|
| **Analytics Dashboard** | Web UI at `localhost:8000` — upload a DB, browse schema, query with English |
| **Auto Schema Extraction** | Reads your SQLite file and displays all tables/columns/types in a sidebar |
| **Self-Correction** | If generated SQL fails, feeds the error back to the model for automatic retry |
| **Chart Visualization** | Numeric results auto-render as bar/line charts (Chart.js) |
| **Query History** | Click any past query to re-run it |
| **QLoRA Fine-Tuning** | Trains on your GPU with 4-bit quantization via Unsloth |
| **Execution-Accuracy Eval** | Runs SQL against real DBs and compares result sets |

## Evaluation Results

We benchmarked MicroSQL against the base model and Claude 3.5 Sonnet on a held-out subset of the **BIRD-SQL** development set.

| Model | Execution Accuracy | Improvement |
|---|---|---|
| **MicroSQL (Fine-tuned)** | **68.8%** | **+29.2%** vs Base |
| Base Qwen 2.5-1.5B | 39.6% | - |
| Claude 3.5 Sonnet | ~100% | Reference |

The fine-tuned model demonstrates **strong schema linking capabilities** and **correct SQL syntax** for the domain, significantly outperforming the base model.

## Quick Start

```bash
# 1. install deps
pip3 install -r requirements.txt

# 2. prepare training data
python3 -m data.prepare_dataset

# 3. fine-tune (dry run first to verify GPU setup)
python3 -m train.train_qlora --dry-run
python3 -m train.train_qlora --max-steps 6190    # ~2 hours on 3050

# 4. merge adapter into base model
python3 -m train.merge_adapter

# 5. launch dashboard
python3 -m serve.app
# → open http://localhost:8000
```

## Dashboard

Once the server is running, open `http://localhost:8000`:

1. **Upload** a `.sqlite` / `.db` file (drag-and-drop or file picker)
2. **Schema** auto-populates in the left sidebar — expand tables to see columns and types
3. **Ask** a question in the query bar — MicroSQL generates SQL, executes it, and shows results
4. **Charts** render automatically when results have numeric columns
5. **History** of past queries shown in the sidebar for quick re-use

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Dashboard UI |
| `POST` | `/connect` | Upload SQLite DB, returns `db_id` + schema |
| `POST` | `/ask` | NL question + `db_id` → SQL + results |
| `GET` | `/schema/{db_id}` | Get schema for a connected DB |
| `POST` | `/query` | Direct SQL generation (no DB required) |
| `GET` | `/health` | Model status |

## Architecture

```
                    ┌─────────────────────────────────┐
  Upload .sqlite ──→│  FastAPI + Dashboard (port 8000) │
                    │  /connect → schema extraction    │
  "total revenue?" ─→│  /ask → model inference          │
                    │        ↓                         │
                    │  Qwen 2.5 1.5B (QLoRA)           │
                    │        ↓                         │
                    │  SQL → execute on DB              │
                    │        ↓                         │
                    │  error? → self-correct → retry   │
                    │        ↓                         │
                    │  results → table + chart          │
                    └─────────────────────────────────┘
```

## Tech Stack

| Component | Tool |
|---|---|
| Base Model | Qwen 2.5 1.5B Instruct |
| Fine-tuning | Unsloth + QLoRA (4-bit) |
| Dataset | Spider + Gretel Synthetic (balanced) |
| Training | SFTTrainer (trl) |
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS + Chart.js |
| Evaluation | Execution accuracy on BIRD-SQL (69%) |

## Project Structure

```
LLM_SQL/
├── config.py                  # all settings in one place
├── requirements.txt           # python deps
├── README.md                  # this file
├── GUIDE.md                   # detailed project guide
│
├── data/                      # dataset preparation
│   ├── prepare_dataset.py     # downloads + formats training data
│   └── schema_utils.py        # DDL extraction from databases
│
├── train/                     # model training
│   ├── train_qlora.py         # QLoRA fine-tuning script
│   └── merge_adapter.py       # merge LoRA → standalone model
│
├── eval/                      # evaluation
│   └── evaluate.py            # execution-accuracy harness
│
├── serve/                     # web server + dashboard
│   ├── app.py                 # FastAPI app with all endpoints
│   ├── inference.py           # model loading + SQL generation
│   ├── self_correct.py        # self-correction loop
│   ├── db_manager.py          # DB connection + schema + execution
│   └── static/
│       └── dashboard.html     # analytics dashboard UI
│
├── scripts/
│   └── download_spider_dbs.py # downloads Spider eval databases
│
└── outputs/                   # (generated)
    ├── adapter/               # LoRA weights
    └── merged/                # full merged model
```

See [GUIDE.md](GUIDE.md) for detailed documentation of every file and command.
