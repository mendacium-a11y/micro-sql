"""
MicroSQL – Self-Correction Loop.
If generated SQL fails to execute, feeds the error back into the model
to generate a corrected query. Retries up to N times.
"""

import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SELF_CORRECT_MAX_RETRIES


@dataclass
class CorrectionResult:
    """Result of a SQL generation + correction attempt."""
    final_sql: str
    success: bool
    attempts: int
    results: Optional[list] = None
    errors: list[str] = field(default_factory=list)
    sql_history: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "final_sql": self.final_sql,
            "success": self.success,
            "attempts": self.attempts,
            "results": self.results,
            "errors": self.errors,
            "sql_history": self.sql_history,
        }


def execute_sql_safe(db_path: str, sql: str, timeout: float = 5.0) -> tuple[bool, list | str]:
    """
    Execute SQL safely against a SQLite database.
    Returns (success, results_or_error_message).
    """
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA busy_timeout = 5000;")
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()
        return True, {"columns": column_names, "rows": results}
    except sqlite3.Error as e:
        return False, f"SQLite error: {str(e)}"
    except Exception as e:
        return False, f"Execution error: {str(e)}"


def generate_with_self_correction(
    question: str,
    schema: str,
    db_path: Optional[str] = None,
    max_retries: int = SELF_CORRECT_MAX_RETRIES,
) -> CorrectionResult:
    """
    Generate SQL with self-correction loop.

    1. Generate initial SQL from question + schema
    2. If db_path is provided, try to execute it
    3. If execution fails, feed the error back to the model
    4. Retry up to max_retries times

    Args:
        question: Natural language question
        schema: CREATE TABLE DDL statements
        db_path: Optional path to SQLite DB for execution validation
        max_retries: Maximum correction attempts

    Returns:
        CorrectionResult with the final SQL and metadata
    """
    from serve.inference import generate_sql, generate_corrected_sql

    sql_history = []
    errors = []

    # Step 1: Initial generation
    current_sql = generate_sql(question, schema)
    sql_history.append(current_sql)

    # If no DB path, we can't validate — just return the generated SQL
    if db_path is None:
        return CorrectionResult(
            final_sql=current_sql,
            success=True,  # "success" meaning we generated something
            attempts=1,
            sql_history=sql_history,
        )

    # Step 2: Try to execute and self-correct
    for attempt in range(1, max_retries + 1):
        success, result = execute_sql_safe(db_path, current_sql)

        if success:
            return CorrectionResult(
                final_sql=current_sql,
                success=True,
                attempts=attempt,
                results=result,
                errors=errors,
                sql_history=sql_history,
            )

        # Execution failed — record the error
        error_msg = str(result)
        errors.append(f"Attempt {attempt}: {error_msg}")

        if attempt >= max_retries:
            break

        # Step 3: Feed error back to model for correction
        current_sql = generate_corrected_sql(
            question=question,
            schema=schema,
            failed_sql=current_sql,
            error=error_msg,
        )
        sql_history.append(current_sql)

    # All retries exhausted
    return CorrectionResult(
        final_sql=current_sql,
        success=False,
        attempts=max_retries,
        errors=errors,
        sql_history=sql_history,
    )
