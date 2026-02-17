"""
MicroSQL – FastAPI Application.
Serves the fine-tuned text-to-SQL model with self-correction.
"""

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import API_HOST, API_PORT, SELF_CORRECT_MAX_RETRIES


# ── Request / Response schemas ────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""
    question: str = Field(..., description="Natural language question to convert to SQL")
    db_schema: str = Field(..., description="CREATE TABLE DDL statements for the target database")
    db_path: Optional[str] = Field(
        None,
        description="Path to SQLite DB for execution validation and self-correction"
    )
    self_correct: bool = Field(
        True,
        description="Enable self-correction (requires db_path)"
    )
    max_retries: int = Field(
        SELF_CORRECT_MAX_RETRIES,
        description="Max self-correction retries",
        ge=1, le=10,
    )

    model_config = {"json_schema_extra": {
        "examples": [{
            "question": "How many users signed up last week?",
            "db_schema": "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, signup_date DATE);",
            "db_path": None,
            "self_correct": True,
        }]
    }}


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""
    sql: str = Field(..., description="Generated SQL query")
    success: bool = Field(..., description="Whether SQL executed successfully (if db_path provided)")
    attempts: int = Field(..., description="Number of generation attempts")
    execution_results: Optional[dict] = Field(None, description="Query results if db_path was provided")
    errors: list[str] = Field(default_factory=list, description="Error messages from failed attempts")
    sql_history: list[str] = Field(default_factory=list, description="All SQL versions generated")
    generation_time_s: float = Field(..., description="Total generation time in seconds")


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str
    model: str
    model_loaded: bool


# ── App lifecycle ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup."""
    print("🚀 Loading model...")
    from serve.inference import load_model, get_model_path
    model_path = get_model_path()
    load_model(model_path)
    app.state.model_path = model_path
    print("✅ Model loaded. API ready.")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="MicroSQL",
    description=(
        "Fine-tuned Qwen 2.5 1.5B for text-to-SQL conversion. "
        "Features self-correction: if generated SQL fails to execute, "
        "the error is fed back into the model for automatic retry."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — reports model status."""
    from serve.inference import _model

    model_path = getattr(app.state, "model_path", "unknown")
    return HealthResponse(
        status="ok" if _model is not None else "model_not_loaded",
        model=model_path,
        model_loaded=_model is not None,
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """
    Convert a natural language question to SQL.

    If `db_path` is provided and `self_correct` is enabled,
    the generated SQL will be executed and automatically corrected
    if it fails.
    """
    from serve.inference import _model
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    if req.self_correct and req.db_path:
        # Use self-correction loop
        from serve.self_correct import generate_with_self_correction

        result = generate_with_self_correction(
            question=req.question,
            schema=req.db_schema,
            db_path=req.db_path,
            max_retries=req.max_retries,
        )

        elapsed = time.time() - start_time

        return QueryResponse(
            sql=result.final_sql,
            success=result.success,
            attempts=result.attempts,
            execution_results=result.results,
            errors=result.errors,
            sql_history=result.sql_history,
            generation_time_s=round(elapsed, 3),
        )
    else:
        # Simple generation (no self-correction)
        from serve.inference import generate_sql

        sql = generate_sql(req.question, req.db_schema)
        elapsed = time.time() - start_time

        return QueryResponse(
            sql=sql,
            success=True,
            attempts=1,
            sql_history=[sql],
            generation_time_s=round(elapsed, 3),
        )


# ── Run ───────────────────────────────────────────────────────────────────

def main():
    import uvicorn
    print(f"\n{'=' * 50}")
    print(f"  MicroSQL API Server")
    print(f"  http://{API_HOST}:{API_PORT}")
    print(f"  Docs: http://localhost:{API_PORT}/docs")
    print(f"{'=' * 50}\n")
    uvicorn.run(
        "serve.app:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
