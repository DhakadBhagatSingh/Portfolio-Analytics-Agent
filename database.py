"""In-memory SQLite database built from the provided schema and CSVs, plus safe,
read-only query execution.

Every query goes through two stages:
  1. validate_query: checks the text and parameters, then has SQLite *compile* the
     statement (EXPLAIN QUERY PLAN) with the read-only authorizer on. Syntax errors,
     unknown tables/columns, wrong parameter counts and any non-read action are caught
     here, before anything runs.
  2. run_select: runs the validated statement with the same authorizer, a time limit
     and a row limit.
"""

import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from config import PROJECT_DIR

logger = logging.getLogger("portfolio_agent.database")

DEFAULT_SCHEMA_PATH = PROJECT_DIR / "database_schema.sql"
DEFAULT_DATA_DIR = PROJECT_DIR / "data"

# Parents before children, so foreign keys are satisfied on insert.
TABLE_LOAD_ORDER = [
    "sectors", "securities", "benchmarks", "portfolios", "holdings",
    "transactions", "historical_prices", "portfolio_performance", "risk_metrics",
]

# One connection is shared (e.g. by Streamlit sessions). The authorizer and progress
# handler are per connection, so queries are run one at a time. They take milliseconds.
_DB_LOCK = threading.RLock()

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                    sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_LEADING_COMMENTS = re.compile(r"^\s*(?:--[^\n]*(?:\n|$)|/\*.*?\*/)", re.DOTALL)


class QueryError(Exception):
    """A query was rejected or failed.

    kind:    invalid | not_allowed | syntax | unknown_object | parameters | timeout | database
    message: plain-language explanation for the user
    detail:  SQLite's own message (also given to the model so it can fix the query)
    """

    def __init__(self, kind: str, message: str, detail: Optional[str] = None):
        super().__init__(message)
        self.kind, self.message, self.detail = kind, message, detail or message

    def __str__(self) -> str:
        return self.message if self.detail == self.message else f"{self.message} ({self.detail})"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def create_database(schema_path: Path = DEFAULT_SCHEMA_PATH, data_dir: Path = DEFAULT_DATA_DIR) -> sqlite3.Connection:
    """Create an in-memory database from the schema file and the CSVs."""
    schema_path, data_dir = Path(schema_path), Path(data_dir)
    if not schema_path.is_file():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    started = time.perf_counter()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(schema_path.read_text(encoding="utf-8"))

    for table in TABLE_LOAD_ORDER:
        csv_path = data_dir / f"{table}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        # Only empty cells become NULL (by default pandas also turns "NA", "null", ... into NULL).
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        _check_columns(conn, table, list(df.columns))
        df.to_sql(table, conn, if_exists="append", index=False)
        logger.debug("Loaded %d rows into %s", len(df), table)

    violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        raise ValueError(f"Foreign key violations after loading data: {violations[:5]}")
    conn.commit()
    logger.info("Database loaded in %.0f ms", (time.perf_counter() - started) * 1000)
    return conn


def table_columns(conn: sqlite3.Connection) -> dict:
    """{table: [columns]} for every table, read from SQLite itself."""
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    # Table names come from sqlite_master, not from user input; PRAGMA cannot take bound parameters.
    return {t: [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')] for t in tables}


def _check_columns(conn: sqlite3.Connection, table: str, csv_columns: list) -> None:
    expected = table_columns(conn).get(table)
    if expected is None:
        raise ValueError(f"Table {table} is not defined in the schema.")
    if sorted(csv_columns) != sorted(expected):
        raise ValueError(f"Columns in {table}.csv {csv_columns} do not match table {table} {expected}.")


# ---------------------------------------------------------------------------
# Validation and execution
# ---------------------------------------------------------------------------

def _read_only_authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _clean_sql(sql: str) -> str:
    sql = sql.strip()
    while True:  # drop leading comments so the first keyword can be checked
        stripped = _LEADING_COMMENTS.sub("", sql, count=1).strip()
        if stripped == sql:
            break
        sql = stripped
    return sql.rstrip(";").strip()


def _check_params(params) -> tuple:
    if params is None:
        return ()
    if isinstance(params, (str, bytes)) or not isinstance(params, Sequence):
        raise QueryError("invalid", "Query parameters must be a list of values.")
    for value in params:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise QueryError("invalid", f"Query parameter {value!r} must be text or a number.")
    return tuple(params)


def _to_query_error(exc: sqlite3.Error, timeout_seconds: float) -> QueryError:
    detail = f"{type(exc).__name__}: {exc}"
    text = str(exc).lower()
    if "one statement at a time" in text:
        return QueryError("not_allowed", "Only one SQL statement can be run at a time.", detail)
    if "binding" in text:
        return QueryError("parameters", "The number of parameters does not match the ? placeholders.", detail)
    if "not authorized" in text:
        return QueryError("not_allowed", "The query tried to do something other than read data.", detail)
    if "interrupted" in text:
        return QueryError("timeout", f"The query took longer than {timeout_seconds:g} seconds and was stopped.", detail)
    if "no such" in text:
        return QueryError("unknown_object", "The query uses a table, column or function that does not exist.", detail)
    if "syntax error" in text or "incomplete input" in text or "unrecognized token" in text:
        return QueryError("syntax", "The query has a syntax error.", detail)
    return QueryError("database", "The database could not run the query.", detail)


def validate_query(conn: sqlite3.Connection, sql, params=None, max_sql_chars: int = 5000) -> tuple:
    """Check a query without running it. Returns (clean_sql, params) or raises QueryError."""
    if not isinstance(sql, str):
        raise QueryError("invalid", "The SQL query must be text.")
    clean = _clean_sql(sql)
    if not clean:
        raise QueryError("invalid", "The SQL query is empty.")
    if len(clean) > max_sql_chars:
        raise QueryError("invalid", f"The SQL query is too long ({len(clean)} characters, limit {max_sql_chars}).")
    first_word = clean.split(None, 1)[0].upper()
    if first_word not in ("SELECT", "WITH"):
        raise QueryError("not_allowed", f"Only SELECT queries are allowed (this one starts with {first_word}).")
    params = _check_params(params)

    with _DB_LOCK:
        conn.set_authorizer(_read_only_authorizer)
        try:
            # Compiles the statement (names, syntax, permissions, parameter count) without running it.
            plan = conn.execute(f"EXPLAIN QUERY PLAN {clean}", params).fetchall()
        except sqlite3.Error as exc:
            raise _to_query_error(exc, 0) from exc
        finally:
            conn.set_authorizer(None)
    logger.debug("Query plan: %s", [row[-1] for row in plan])
    return clean, params


def run_select(conn: sqlite3.Connection, sql, params=None, *, timeout_seconds: float = 10,
               max_rows: int = 10_000, max_sql_chars: int = 5000) -> dict:
    """Validate, then run one read-only query.

    Returns {"columns": [...], "rows": [[...]], "truncated": bool}. Raises QueryError.
    """
    clean, params = validate_query(conn, sql, params, max_sql_chars)
    deadline = time.monotonic() + timeout_seconds

    with _DB_LOCK:
        conn.set_authorizer(_read_only_authorizer)
        # Called every 10k SQLite instructions; a non-zero return aborts the query.
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cursor = conn.execute(clean, params)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            rows = [list(r) for r in cursor.fetchmany(max_rows + 1)]
        except sqlite3.Error as exc:
            raise _to_query_error(exc, timeout_seconds) from exc
        finally:
            conn.set_progress_handler(None, 0)
            conn.set_authorizer(None)

    truncated = len(rows) > max_rows
    if truncated:
        rows = rows[:max_rows]
        logger.warning("Result truncated to %d rows", max_rows)
    return {"columns": columns, "rows": rows, "truncated": truncated}
