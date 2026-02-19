"""
Database manager — handles DB connections, schema extraction, and safe query execution.
Supports SQLite (file upload), PostgreSQL, and MySQL.
"""

import sqlite3
import uuid
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import UPLOAD_DIR


class DBType(str, Enum):
    SQLITE = "sqlite"
    POSTGRES = "postgresql"
    MYSQL = "mysql"


@dataclass
class DatabaseInfo:
    db_id: str
    db_type: DBType
    name: str
    connection_info: str  # file path for sqlite, connection string for pg/mysql
    schema_ddl: str
    tables: list[dict] = field(default_factory=list)


# In-memory registry of connected databases
_databases: dict[str, DatabaseInfo] = {}


# ── SQLite ────────────────────────────────────────────────────────────────

def _extract_sqlite_schema(db_path: str) -> tuple[str, list[dict]]:
    """Extract schema from SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    tables_raw = cursor.fetchall()

    ddl_parts = []
    tables_meta = []

    for table_name, create_sql in tables_raw:
        if create_sql:
            ddl_parts.append(create_sql + ";")

        cursor.execute(f"PRAGMA table_info('{table_name}')")
        columns = cursor.fetchall()

        try:
            cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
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


def _execute_sqlite(db_path: str, sql: str, timeout: float = 10.0) -> dict:
    """Execute read-only query on SQLite."""
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.cursor()
        cursor.execute(sql)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()

        results = [dict(zip(columns, row)) for row in rows]
        return {"success": True, "columns": columns, "rows": results, "row_count": len(results)}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── PostgreSQL ────────────────────────────────────────────────────────────

def _extract_postgres_schema(conn_string: str) -> tuple[str, list[dict]]:
    """Extract schema from PostgreSQL database."""
    import psycopg2

    conn = psycopg2.connect(conn_string)
    cursor = conn.cursor()

    # Get all tables in public schema
    cursor.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name
    """)
    table_names = [row[0] for row in cursor.fetchall()]

    ddl_parts = []
    tables_meta = []

    for table_name in table_names:
        # Get columns
        cursor.execute("""
            SELECT column_name, data_type, is_nullable,
                   column_default, character_maximum_length
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position
        """, (table_name,))
        columns_raw = cursor.fetchall()

        # Get primary keys
        cursor.execute("""
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
            WHERE tc.table_schema = 'public' AND tc.table_name = %s
              AND tc.constraint_type = 'PRIMARY KEY'
        """, (table_name,))
        pk_columns = {row[0] for row in cursor.fetchall()}

        # Get row count
        try:
            cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
            row_count = cursor.fetchone()[0]
        except Exception:
            row_count = -1

        # Build DDL
        col_defs = []
        col_list = []
        for col_name, data_type, nullable, default, max_len in columns_raw:
            type_str = data_type.upper()
            if max_len:
                type_str = f"{type_str}({max_len})"

            parts = [f'"{col_name}"', type_str]
            if col_name in pk_columns:
                parts.append("PRIMARY KEY")
            if nullable == "NO" and col_name not in pk_columns:
                parts.append("NOT NULL")
            col_defs.append("  " + " ".join(parts))

            col_list.append({
                "name": col_name,
                "type": type_str,
                "primary_key": col_name in pk_columns,
            })

        ddl = f'CREATE TABLE "{table_name}" (\n' + ",\n".join(col_defs) + "\n);"
        ddl_parts.append(ddl)

        tables_meta.append({
            "name": table_name,
            "columns": col_list,
            "row_count": row_count,
        })

    conn.close()
    return "\n\n".join(ddl_parts), tables_meta


def _execute_postgres(conn_string: str, sql: str) -> dict:
    """Execute read-only query on PostgreSQL."""
    import psycopg2
    try:
        conn = psycopg2.connect(conn_string)
        conn.set_session(readonly=True, autocommit=True)
        cursor = conn.cursor()
        cursor.execute(sql)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()

        results = [dict(zip(columns, _convert_row(row))) for row in rows]
        return {"success": True, "columns": columns, "rows": results, "row_count": len(results)}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── MySQL ─────────────────────────────────────────────────────────────────

def _extract_mysql_schema(conn_string: str) -> tuple[str, list[dict]]:
    """Extract schema from MySQL database. Expects: mysql://user:pass@host:port/dbname"""
    import mysql.connector
    from urllib.parse import urlparse

    parsed = urlparse(conn_string)
    config = {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 3306,
        "user": parsed.username or "root",
        "password": parsed.password or "",
        "database": parsed.path.lstrip("/"),
    }

    conn = mysql.connector.connect(**config)
    cursor = conn.cursor()
    db_name = config["database"]

    # Get tables
    cursor.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = %s AND table_type = 'BASE TABLE'
        ORDER BY table_name
    """, (db_name,))
    table_names = [row[0] for row in cursor.fetchall()]

    ddl_parts = []
    tables_meta = []

    for table_name in table_names:
        # Get columns
        cursor.execute("""
            SELECT column_name, column_type, is_nullable, column_key, extra
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position
        """, (db_name, table_name))
        columns_raw = cursor.fetchall()

        # Get row count
        try:
            cursor.execute(f"SELECT COUNT(*) FROM `{table_name}`")
            row_count = cursor.fetchone()[0]
        except Exception:
            row_count = -1

        col_defs = []
        col_list = []
        for col_name, col_type, nullable, col_key, extra in columns_raw:
            is_pk = col_key == "PRI"
            type_str = col_type.upper()

            parts = [f"`{col_name}`", type_str]
            if is_pk:
                parts.append("PRIMARY KEY")
            if "auto_increment" in (extra or "").lower():
                parts.append("AUTO_INCREMENT")
            if nullable == "NO" and not is_pk:
                parts.append("NOT NULL")
            col_defs.append("  " + " ".join(parts))

            col_list.append({
                "name": col_name,
                "type": type_str,
                "primary_key": is_pk,
            })

        ddl = f"CREATE TABLE `{table_name}` (\n" + ",\n".join(col_defs) + "\n);"
        ddl_parts.append(ddl)

        tables_meta.append({
            "name": table_name,
            "columns": col_list,
            "row_count": row_count,
        })

    conn.close()
    return "\n\n".join(ddl_parts), tables_meta


def _execute_mysql(conn_string: str, sql: str) -> dict:
    """Execute read-only query on MySQL."""
    import mysql.connector
    from urllib.parse import urlparse

    parsed = urlparse(conn_string)
    config = {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 3306,
        "user": parsed.username or "root",
        "password": parsed.password or "",
        "database": parsed.path.lstrip("/"),
    }

    try:
        conn = mysql.connector.connect(**config)
        cursor = conn.cursor()
        cursor.execute(sql)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()

        results = [dict(zip(columns, _convert_row(row))) for row in rows]
        return {"success": True, "columns": columns, "rows": results, "row_count": len(results)}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Helpers ───────────────────────────────────────────────────────────────

def _convert_row(row: tuple) -> tuple:
    """Convert non-JSON-serializable types (Decimal, datetime, etc.)."""
    from decimal import Decimal
    from datetime import date, datetime, timedelta

    converted = []
    for val in row:
        if isinstance(val, Decimal):
            converted.append(float(val))
        elif isinstance(val, (date, datetime)):
            converted.append(val.isoformat())
        elif isinstance(val, timedelta):
            converted.append(str(val))
        elif isinstance(val, bytes):
            converted.append(val.decode("utf-8", errors="replace"))
        else:
            converted.append(val)
    return tuple(converted)


# ── Schema + Execute dispatch ─────────────────────────────────────────────

_SCHEMA_EXTRACTORS = {
    DBType.SQLITE: lambda info: _extract_sqlite_schema(info),
    DBType.POSTGRES: lambda info: _extract_postgres_schema(info),
    DBType.MYSQL: lambda info: _extract_mysql_schema(info),
}

_EXECUTORS = {
    DBType.SQLITE: lambda info, sql: _execute_sqlite(info, sql),
    DBType.POSTGRES: lambda info, sql: _execute_postgres(info, sql),
    DBType.MYSQL: lambda info, sql: _execute_mysql(info, sql),
}


# ── Public API ────────────────────────────────────────────────────────────

def connect_sqlite(file_path: Path, original_name: str = "") -> DatabaseInfo:
    """Register a SQLite database from a file upload."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    db_id = uuid.uuid4().hex[:12]
    name = original_name or file_path.name

    dest = UPLOAD_DIR / f"{db_id}.sqlite"
    shutil.copy2(str(file_path), str(dest))

    schema_ddl, tables_meta = _extract_sqlite_schema(str(dest))

    info = DatabaseInfo(
        db_id=db_id,
        db_type=DBType.SQLITE,
        name=name,
        connection_info=str(dest),
        schema_ddl=schema_ddl,
        tables=tables_meta,
    )
    _databases[db_id] = info
    return info


def connect_remote(db_type: str, connection_string: str, name: str = "") -> DatabaseInfo:
    """
    Connect to a remote PostgreSQL or MySQL database via connection string.
    PostgreSQL: postgresql://user:pass@host:5432/dbname
    MySQL:      mysql://user:pass@host:3306/dbname
    """
    if db_type == "postgresql":
        dtype = DBType.POSTGRES
    elif db_type == "mysql":
        dtype = DBType.MYSQL
    else:
        raise ValueError(f"Unsupported database type: {db_type}")

    db_id = uuid.uuid4().hex[:12]

    extractor = _SCHEMA_EXTRACTORS[dtype]
    schema_ddl, tables_meta = extractor(connection_string)

    info = DatabaseInfo(
        db_id=db_id,
        db_type=dtype,
        name=name or f"{db_type}:{db_id}",
        connection_info=connection_string,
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
        {"db_id": db.db_id, "name": db.name, "db_type": db.db_type.value, "tables": len(db.tables)}
        for db in _databases.values()
    ]


def execute_query(db_id: str, sql: str, timeout: float = 10.0) -> dict:
    """Execute SQL on a connected database (any type). Read-only."""
    db = _databases.get(db_id)
    if not db:
        return {"success": False, "error": f"Database '{db_id}' not found"}

    executor = _EXECUTORS[db.db_type]
    return executor(db.connection_info, sql)
