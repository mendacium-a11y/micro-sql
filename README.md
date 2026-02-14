# MicroSQL – Fine-Tuned Text-to-SQL Microservice

A specialized microservice that converts natural language questions into executable SQL queries using a fine-tuned **Qwen 2.5 1.5B** model.

## Features

- **QLoRA Fine-Tuning** via Unsloth – trains on RTX 3050 (6 GB VRAM)
- **Execution-Accuracy Evaluation** – runs generated SQL against real databases
- **Self-Correction** – if SQL fails, feeds the error back into the model for automatic retry
- **FastAPI Serving** – production-ready `/query` endpoint

## Quick Start

```bash
# 1. Install dependencies
pip3 install -r requirements.txt

# 2. Prepare dataset
python3 -m data.prepare_dataset

# 3. Download Spider SQLite databases (for evaluation)
python3 -m scripts.download_spider_dbs

# 4. Fine-tune
python3 -m train.train_qlora

# 5. Merge adapter
python3 -m train.merge_adapter

# 6. Evaluate
python3 -m eval.evaluate

# 7. Serve
python3 -m serve.app
```

## Architecture

```
NL Question → Prompt Template → Qwen 2.5 1.5B (QLoRA) → SQL
                                                          ↓
                                                    Execute on DB
                                                          ↓
                                              Error? → Self-Correct → Retry
```

## Tech Stack

| Component | Tool |
|---|---|
| Base Model | Qwen 2.5 1.5B Instruct |
| Fine-tuning | Unsloth + QLoRA (4-bit) |
| Dataset | Spider (via HuggingFace) |
| Training | SFTTrainer (trl) |
| Serving | FastAPI + Uvicorn |
| Evaluation | Execution accuracy on SQLite |
