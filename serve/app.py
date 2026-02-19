"""
MicroSQL – FastAPI Application.
Serves the fine-tuned text-to-SQL model with a web dashboard.
"""

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import API_HOST, API_PORT, SELF_CORRECT_MAX_RETRIES, UPLOAD_DIR


# ── Schemas ───────────────────────────────────────────────────────────────

class ConnectRemoteRequest(BaseModel):
    db_type: str = Field(..., description="Database type: 'postgresql' or 'mysql'")
    connection_string: str = Field(..., description="Connection string, e.g. postgresql://user:pass@host:5432/dbname")
    name: str = Field("", description="Optional display name")

class AskRequest(BaseModel):
    db_id: str = Field(..., description="Database ID from /connect")
    question: str = Field(..., description="Natural language question")

class AskResponse(BaseModel):
    sql: str
    success: bool
    attempts: int
    execution: Optional[dict] = None
    errors: list[str] = Field(default_factory=list)
    sql_history: list[str] = Field(default_factory=list)
    generation_time_s: float

class QueryRequest(BaseModel):
    """Legacy /query endpoint — still works for direct use."""
    question: str = Field(..., description="Natural language question")
    db_schema: str = Field(..., description="CREATE TABLE DDL")
    db_path: Optional[str] = None
    self_correct: bool = True
    max_retries: int = Field(SELF_CORRECT_MAX_RETRIES, ge=1, le=10)

class QueryResponse(BaseModel):
    sql: str
    success: bool
    attempts: int
    execution_results: Optional[dict] = None
    errors: list[str] = Field(default_factory=list)
    sql_history: list[str] = Field(default_factory=list)
    generation_time_s: float

class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool


# ── App lifecycle ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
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
    description="Natural language SQL analytics — connect a database and query it in plain English.",
    version="2.0.0",
    lifespan=lifespan,
)

# Serve static files
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Dashboard ─────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def dashboard():
    """Serve the analytics dashboard."""
    html_path = STATIC_DIR / "dashboard.html"
    if not html_path.exists():
        raise HTTPException(404, "Dashboard not found")
    return FileResponse(str(html_path))


# ── Database endpoints ────────────────────────────────────────────────────

@app.post("/connect")
async def connect_db(file: UploadFile = File(...)):
    """Upload a SQLite database and extract its schema."""
    from serve.db_manager import connect_sqlite

    if not file.filename:
        raise HTTPException(400, "No file provided")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    import tempfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite")
    content = await file.read()
    tmp.write(content)
    tmp.close()

    try:
        info = connect_sqlite(Path(tmp.name), original_name=file.filename)
        return {
            "db_id": info.db_id,
            "db_type": info.db_type.value,
            "name": info.name,
            "tables": info.tables,
            "schema_ddl": info.schema_ddl,
        }
    except Exception as e:
        raise HTTPException(400, f"Failed to connect database: {e}")
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@app.post("/connect-remote")
async def connect_remote_db(req: ConnectRemoteRequest):
    """Connect to a remote PostgreSQL or MySQL database."""
    from serve.db_manager import connect_remote

    if req.db_type not in ("postgresql", "mysql"):
        raise HTTPException(400, "db_type must be 'postgresql' or 'mysql'")

    try:
        info = connect_remote(
            db_type=req.db_type,
            connection_string=req.connection_string,
            name=req.name,
        )
        return {
            "db_id": info.db_id,
            "db_type": info.db_type.value,
            "name": info.name,
            "tables": info.tables,
            "schema_ddl": info.schema_ddl,
        }
    except ImportError as e:
        raise HTTPException(400, f"Missing driver: {e}. Install psycopg2-binary or mysql-connector-python.")
    except Exception as e:
        raise HTTPException(400, f"Failed to connect: {e}")


@app.get("/schema/{db_id}")
async def get_schema(db_id: str):
    """Get schema for a connected database."""
    from serve.db_manager import get_database
    db = get_database(db_id)
    if not db:
        raise HTTPException(404, f"Database '{db_id}' not found")
    return {
        "db_id": db.db_id,
        "name": db.name,
        "schema_ddl": db.schema_ddl,
        "tables": db.tables,
    }


@app.get("/overview/{db_id}")
async def get_overview(db_id: str):
    """Auto-generate a database overview with stats and sample data."""
    from serve.db_manager import get_database, execute_query

    db = get_database(db_id)
    if not db:
        raise HTTPException(404, f"Database '{db_id}' not found")

    # Summary stats
    total_tables = len(db.tables)
    total_rows = sum(t.get("row_count", 0) for t in db.tables)
    total_columns = sum(len(t.get("columns", [])) for t in db.tables)

    # Table sizes sorted by row count
    table_sizes = sorted(
        [{"name": t["name"], "rows": t.get("row_count", 0), "columns": len(t.get("columns", []))}
         for t in db.tables],
        key=lambda x: x["rows"], reverse=True
    )

    # Sample data from top 3 largest tables (5 rows each)
    previews = []
    for t in table_sizes[:3]:
        result = execute_query(db_id, f'SELECT * FROM "{t["name"]}" LIMIT 5')
        if result.get("success"):
            previews.append({
                "table": t["name"],
                "columns": result["columns"],
                "rows": result["rows"],
                "total_rows": t["rows"],
            })

    return {
        "db_id": db.db_id,
        "name": db.name,
        "db_type": db.db_type.value,
        "stats": {
            "total_tables": total_tables,
            "total_rows": total_rows,
            "total_columns": total_columns,
        },
        "table_sizes": table_sizes,
        "previews": previews,
    }


# ── Query endpoints ───────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    """
    Ask a question about a connected database.
    Generates SQL, executes it, and returns results.
    """
    from serve.inference import _model, generate_sql
    from serve.db_manager import get_database, execute_query

    if _model is None:
        raise HTTPException(503, "Model not loaded")

    db = get_database(req.db_id)
    if not db:
        raise HTTPException(404, f"Database '{req.db_id}' not found")

    start = time.time()

    # Try with self-correction
    from serve.self_correct import generate_with_self_correction
    result = generate_with_self_correction(
        question=req.question,
        schema=db.schema_ddl,
        db_path=db.connection_info,
        max_retries=SELF_CORRECT_MAX_RETRIES,
    )

    elapsed = time.time() - start

    # If self-correction succeeded, get full results
    execution = None
    if result.success:
        execution = execute_query(req.db_id, result.final_sql)
    else:
        execution = {"success": False, "error": result.errors[-1] if result.errors else "SQL generation failed"}

    return AskResponse(
        sql=result.final_sql,
        success=result.success,
        attempts=result.attempts,
        execution=execution,
        errors=result.errors,
        sql_history=result.sql_history,
        generation_time_s=round(elapsed, 3),
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Legacy endpoint — direct SQL generation with optional self-correction."""
    from serve.inference import _model, generate_sql

    if _model is None:
        raise HTTPException(503, "Model not loaded")

    start = time.time()

    if req.self_correct and req.db_path:
        from serve.self_correct import generate_with_self_correction
        result = generate_with_self_correction(
            question=req.question,
            schema=req.db_schema,
            db_path=req.db_path,
            max_retries=req.max_retries,
        )
        elapsed = time.time() - start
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
        sql = generate_sql(req.question, req.db_schema)
        elapsed = time.time() - start
        return QueryResponse(
            sql=sql,
            success=True,
            attempts=1,
            sql_history=[sql],
            generation_time_s=round(elapsed, 3),
        )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check."""
    from serve.inference import _model
    model_path = getattr(app.state, "model_path", "unknown")
    return HealthResponse(
        status="ok" if _model is not None else "model_not_loaded",
        model=model_path,
        model_loaded=_model is not None,
    )


# ── Run ───────────────────────────────────────────────────────────────────

def main():
    import uvicorn
    print(f"\n{'=' * 50}")
    print(f"  MicroSQL Analytics Dashboard")
    print(f"  http://localhost:{API_PORT}")
    print(f"  API docs: http://localhost:{API_PORT}/docs")
    print(f"{'=' * 50}\n")
    uvicorn.run(
        "serve.app:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
