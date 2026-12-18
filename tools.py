"""The two tools the agent can choose from:

1. sql_query           - run a read-only SQL query (with bound parameters) written by the model.
2. exposure_calculator - sector exposure breakdown of one portfolio, equities only.
"""

import difflib
import logging
import sqlite3
from collections import defaultdict

from database import run_select

logger = logging.getLogger("portfolio_agent.tools")

MAX_PORTFOLIO_NAME_CHARS = 200


class ToolError(Exception):
    """A tool could not produce a result (bad input, unknown portfolio, ...)."""


# ---------------------------------------------------------------------------
# Tool 1: SQL query
# ---------------------------------------------------------------------------

def sql_query(conn: sqlite3.Connection, sql, params=None, **limits) -> dict:
    """Run a read-only query. Values from the question are passed in `params` and
    bound to ? placeholders, never pasted into the SQL text.

    Returns {"columns", "rows", "truncated"}. Raises database.QueryError.
    `limits` are passed to run_select (timeout_seconds, max_rows, max_sql_chars).
    """
    return run_select(conn, sql, params, **limits)


# ---------------------------------------------------------------------------
# Tool 2: Exposure calculator
# ---------------------------------------------------------------------------

def resolve_portfolio(conn: sqlite3.Connection, identifier) -> tuple:
    """Turn a portfolio name (exact, different case, partial or slightly misspelled)
    or a numeric portfolio_id into (portfolio_id, portfolio_name).

    Raises ToolError when nothing matches or the input is ambiguous, rather than guessing.
    """
    if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
        raise ToolError("The portfolio must be given as a name or a portfolio_id.")
    text = " ".join(str(identifier).split())
    if not text:
        raise ToolError("No portfolio given.")
    if len(text) > MAX_PORTFOLIO_NAME_CHARS:
        raise ToolError("The portfolio name is too long.")

    portfolios = run_select(conn, "SELECT portfolio_id, portfolio_name FROM portfolios")["rows"]

    # 1. Numeric portfolio_id
    if text.isdigit():
        for pid, name in portfolios:
            if pid == int(text):
                return pid, name
        raise ToolError(f"No portfolio with portfolio_id {text}.")

    by_lower = {name.lower(): (pid, name) for pid, name in portfolios}
    key = text.lower()

    # 2. Exact name, ignoring case and extra spaces
    if key in by_lower:
        return by_lower[key]

    # 3. Partial name, e.g. "international equity" -> "International Equity Fund"
    partial = [by_lower[name] for name in by_lower if key in name]
    if len(partial) == 1:
        logger.info("Portfolio '%s' matched by partial name to '%s'", text, partial[0][1])
        return partial[0]
    if len(partial) > 1:
        names = ", ".join(name for _, name in partial)
        raise ToolError(f"'{text}' matches several portfolios: {names}. Please be more specific.")

    # 4. Close spelling, e.g. "Tech Inovation Fund"
    close = difflib.get_close_matches(key, list(by_lower), n=2, cutoff=0.8)
    if len(close) == 1:
        logger.info("Portfolio '%s' matched by spelling to '%s'", text, by_lower[close[0]][1])
        return by_lower[close[0]]

    known = ", ".join(sorted(name for _, name in portfolios))
    raise ToolError(f"Unknown portfolio '{text}'. Known portfolios: {known}.")


def exposure_calculator(conn: sqlite3.Connection, portfolio_name) -> dict:
    """Sector exposures of one portfolio from each holding's current_weight. Bonds are ignored.

    Each sector is reported two ways:
      exposure_pct          share of the portfolio's equity holdings (sums to 100%)
      portfolio_weight_pct  share of the whole portfolio (bonds still in the base)
    """
    portfolio_id, name = resolve_portfolio(conn, portfolio_name)

    holdings = run_select(
        conn,
        """
        SELECT s.symbol, s.asset_type, sec.sector_name, h.current_weight
        FROM holdings h
        JOIN securities s ON s.security_id = h.security_id
        LEFT JOIN sectors sec ON sec.sector_id = s.sector_id
        WHERE h.portfolio_id = ?
        """,
        [portfolio_id],
    )["rows"]
    if not holdings:
        raise ToolError(f"Portfolio '{name}' has no holdings.")

    stocks = [row for row in holdings if row[1] == "Stock"]
    bond_weight = sum((row[3] or 0.0 for row in holdings if row[1] != "Stock"), 0.0)

    missing_weight = [row[0] for row in stocks if row[3] is None]
    if missing_weight:
        raise ToolError(f"Missing current_weight for: {', '.join(missing_weight)}.")

    sector_weights = defaultdict(float)
    for _symbol, _type, sector, weight in stocks:
        sector_weights[sector or "Unclassified"] += weight
    equity_weight = sum(sector_weights.values(), 0.0)

    result = {
        "portfolio_id": portfolio_id,
        "portfolio_name": name,
        "equity_weight_pct": round(equity_weight * 100, 2),
        "excluded_bond_weight_pct": round(bond_weight * 100, 2),
        "columns": ["sector", "exposure_pct", "portfolio_weight_pct"],
        "rows": [],
    }
    if equity_weight <= 0:
        result["note"] = f"'{name}' holds no equities, so there is no sector exposure to report."
        return result

    for sector, weight in sorted(sector_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        result["rows"].append([sector, round(weight / equity_weight * 100, 2), round(weight * 100, 2)])
    return result
