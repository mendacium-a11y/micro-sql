"""
Database manager — handles DB uploads, schema extraction, and safe query execution.
"""

import sqlite3
import uuid
import shutil
from pathlib import Path
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import UPLOAD_DIR


@dataclass
class DatabaseInfo:
    db_id: str
    name: str
    path: Path
    schema_ddl: str
    tables: list[dict] = field(default_factory=list)


# In-memory registry of connected databases
_databases: dict[str, DatabaseInfo] = {}


def _extract_schema(db_path: Path) -> tuple[str, list[dict]]:
    """Extract CREATE TABLE DDL and table metadata from a SQLite database."""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Get all table names
    cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    tables_raw = cursor.fetchall()

    ddl_parts = []
    tables_meta = []

    for table_name, create_sql in tables_raw:
        if create_sql:
            ddl_parts.append(create_sql + ";")

        # Get column info
        cursor.execute(f"PRAGMA table_info('{table_name}')")
        columns = cursor.fetchall()

        # Get row count
        try:
            cursor.execute(f"SELECT COUNT(*) FROM \"{table_name}\"")
            row_count = cursor.fetchone()[0]
        except Exception:
            row_count = -1

        col_list = []
        for col in columns:
            col_list.append({
                "name": col[1],
                "type": col[2] or "TEXT",
                "primary_key": bool(col[5]),
            })

        tables_meta.append({
            "name": table_name,
            "columns": col_list,
            "row_count": row_count,
        })

    conn.close()
    return "\n\n".join(ddl_parts), tables_meta


def connect_database(file_path: Path, original_name: str = "") -> DatabaseInfo:
    """
    Register a database. Copies the file to UPLOAD_DIR and extracts schema.
    Returns DatabaseInfo with db_id for future reference.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    db_id = uuid.uuid4().hex[:12]
    name = original_name or file_path.name

    # Copy to uploads dir
    dest = UPLOAD_DIR / f"{db_id}.sqlite"
    shutil.copy2(str(file_path), str(dest))

    schema_ddl, tables_meta = _extract_schema(dest)

    info = DatabaseInfo(
        db_id=db_id,
        name=name,
        path=dest,
        schema_ddl=schema_ddl,
        tables=tables_meta,
    )
    _databases[db_id] = info
    return info


def get_database(db_id: str) -> DatabaseInfo | None:
    """Look up a connected database by ID."""
    return _databases.get(db_id)


def list_databases() -> list[dict]:
    """Return summary of all connected databases."""
    return [
        {"db_id": db.db_id, "name": db.name, "tables": len(db.tables)}
        for db in _databases.values()
    ]


def execute_query(db_id: str, sql: str, timeout: float = 10.0) -> dict:
    """
    Execute SQL on a connected database. Returns columns + rows.
    Read-only: wraps in a read-only connection.
    """
    db = _databases.get(db_id)
    if not db:
        return {"success": False, "error": f"Database '{db_id}' not found"}

    try:
        conn = sqlite3.connect(str(db.path), timeout=timeout)
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.cursor()
        cursor.execute(sql)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()

        # Convert rows to list of dicts for JSON serialization
        results = [dict(zip(columns, row)) for row in rows]

        return {
            "success": True,
            "columns": columns,
            "rows": results,
            "row_count": len(results),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
