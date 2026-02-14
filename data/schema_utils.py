"""
Schema utilities for Spider dataset.
Extracts CREATE TABLE DDL from Spider's tables.json or directly from SQLite DBs.
"""

import json
import sqlite3
from pathlib import Path
from typing import Optional


def get_schema_from_sqlite(db_path: str | Path) -> str:
    """Extract CREATE TABLE statements directly from a SQLite database."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;"
    )
    schemas = [row[0] for row in cursor.fetchall()]
    conn.close()

    return ";\n".join(schemas) + ";"


def get_schema_from_tables_json(
    tables_json_path: str | Path, db_id: str
) -> Optional[str]:
    """
    Reconstruct CREATE TABLE DDL from Spider's tables.json for a given db_id.
    Returns None if db_id not found.
    """
    tables_json_path = Path(tables_json_path)
    with open(tables_json_path, "r") as f:
        all_dbs = json.load(f)

    db_info = None
    for db in all_dbs:
        if db["db_id"] == db_id:
            db_info = db
            break

    if db_info is None:
        return None

    # Build DDL from tables.json structure
    table_names = db_info["table_names_original"]
    column_names = db_info["column_names_original"]  # [(table_idx, col_name), ...]
    column_types = db_info["column_types"]
    primary_keys = db_info.get("primary_keys", [])
    foreign_keys = db_info.get("foreign_keys", [])  # [(col_idx, col_idx), ...]

    # Group columns by table
    tables = {}
    for col_idx, (table_idx, col_name) in enumerate(column_names):
        if table_idx == -1:
            continue  # skip the "*" wildcard entry
        table_name = table_names[table_idx]
        if table_name not in tables:
            tables[table_name] = []
        col_type = column_types[col_idx] if col_idx < len(column_types) else "TEXT"
        is_pk = col_idx in primary_keys
        tables[table_name].append((col_name, col_type, is_pk))

    # Build DDL
    ddl_parts = []
    for table_name, columns in tables.items():
        col_defs = []
        for col_name, col_type, is_pk in columns:
            pk_str = " PRIMARY KEY" if is_pk else ""
            col_defs.append(f"  {col_name} {col_type}{pk_str}")
        cols_str = ",\n".join(col_defs)
        ddl_parts.append(f"CREATE TABLE {table_name} (\n{cols_str}\n);")

    # Add foreign key info as comments
    fk_comments = []
    for fk_col, ref_col in foreign_keys:
        fk_table_idx, fk_col_name = column_names[fk_col]
        ref_table_idx, ref_col_name = column_names[ref_col]
        fk_table = table_names[fk_table_idx]
        ref_table = table_names[ref_table_idx]
        fk_comments.append(
            f"-- {fk_table}.{fk_col_name} references {ref_table}.{ref_col_name}"
        )

    result = "\n\n".join(ddl_parts)
    if fk_comments:
        result += "\n\n" + "\n".join(fk_comments)

    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python schema_utils.py <path_to_db.sqlite>")
        sys.exit(1)

    print(get_schema_from_sqlite(sys.argv[1]))
