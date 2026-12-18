"""The system prompt: instructions, the schema and the exact values of categorical
columns, all read from the loaded database so the prompt always matches the data."""

import sqlite3

from database import run_select, table_columns

# Text columns whose distinct values are listed in the prompt, so the model uses the
# exact spelling and case stored in the data ('High', not 'high').
CATEGORICAL_COLUMNS = [
    ("portfolios", "portfolio_name"),
    ("portfolios", "status"),
    ("portfolios", "target_risk_level"),
    ("portfolios", "strategy_type"),
    ("portfolios", "benchmark_index"),
    ("sectors", "sector_name"),
    ("sectors", "industry_group"),
    ("securities", "asset_type"),
    ("securities", "symbol"),
    ("securities", "exchange"),
    ("transactions", "transaction_type"),
]

SYSTEM_PROMPT_TEMPLATE = """You are a portfolio analytics assistant. Answer each question by calling exactly one tool.

Choosing a tool:
- exposure_calculator: the question asks for the sector exposure / sector breakdown / sector allocation of ONE portfolio. Pass the exact portfolio name from the list below, even if the user shortens it.
- sql_query: every other question that can be answered from the database.
- If the question cannot be answered from this data, do not call a tool; reply briefly saying why.

Writing SQL:
- SQLite dialect. Exactly one SELECT statement (WITH ... SELECT is allowed). Never modify data.
- Use only the tables and columns in the schema. Join tables on the foreign keys shown.
- Every text value used in a filter or comparison (portfolio names, sector names, statuses, risk levels, symbols, dates, ...) must be a ? placeholder, with the values in `params` in the same order as the placeholders. Do not write these values into the SQL as quoted text. Numbers (LIMIT 5, > 5, ROUND(x, 2)) are written directly in the SQL.
- Text values must exactly match the values listed under "Column values" (they are case-sensitive).
- Select the columns that answer the question plus a readable identifier such as a name or symbol. Do not use SELECT *.
- Add LIMIT only when the question asks for a specific number of results (for example "top 5").

Data notes:
- Bonds (asset_type = 'Bond') have no sector: their sector_id is NULL.
- holdings.current_weight is a fraction of the portfolio (0.18 means 18%).
- Market value of a holding = holdings.quantity * securities.current_price.
- Dates are stored as text in 'YYYY-MM-DD' format.
- portfolios.benchmark_index holds the same codes as benchmarks.benchmark_symbol (join on them).

Schema:
{schema}

Column values:
{values}
"""


def build_system_prompt(conn: sqlite3.Connection) -> str:
    schema = "\n\n".join(row[0] for row in conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL ORDER BY rowid"))

    known = table_columns(conn)
    lines = []
    for table, column in CATEGORICAL_COLUMNS:
        # Identifiers cannot be bound as parameters, so they are checked against the real schema.
        if column not in known.get(table, []):
            raise ValueError(f"CATEGORICAL_COLUMNS lists {table}.{column}, which is not in the schema.")
        rows = run_select(
            conn, f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL ORDER BY 1')["rows"]
        lines.append(f"{table}.{column}: " + ", ".join(f"'{r[0]}'" for r in rows))
    return SYSTEM_PROMPT_TEMPLATE.format(schema=schema, values="\n".join(lines))
