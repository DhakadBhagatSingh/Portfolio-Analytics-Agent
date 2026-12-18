import json
import time

import pytest

from config import PROJECT_DIR
from database import QueryError, run_select, validate_query


def test_tables_loaded_with_expected_row_counts(conn):
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in (
        "sectors", "securities", "benchmarks", "portfolios", "holdings", "transactions",
        "historical_prices", "portfolio_performance", "risk_metrics")}
    assert counts == {"sectors": 10, "securities": 30, "benchmarks": 13, "portfolios": 13, "holdings": 95,
                      "transactions": 24, "historical_prices": 330, "portfolio_performance": 44,
                      "risk_metrics": 44}


def test_empty_csv_cells_become_null_and_prices_are_numbers(conn):
    rows = conn.execute("SELECT sector_id, market_cap, typeof(current_price) FROM securities "
                        "WHERE asset_type = 'Bond'").fetchall()
    assert len(rows) == 5
    assert all(r == (None, None, "real") for r in rows)


def test_every_ground_truth_query_runs(conn):
    questions = json.loads((PROJECT_DIR / "ground_truth_dataset.json").read_text())["questions"]
    for q in questions:
        if q["type"] == "text2sql":
            assert run_select(conn, q["ground_truth"]["sql_query"])["rows"]


def test_bound_parameters_are_used_and_quotes_are_harmless(conn):
    result = run_select(conn, "SELECT SUM(total_aum) FROM portfolios WHERE target_risk_level = ?", ["High"])
    assert result["rows"] == [[85_000_000.0]]
    # A value with a quote is just data when bound, not SQL.
    result = run_select(conn, "SELECT COUNT(*) FROM portfolios WHERE portfolio_name = ?", ["x' OR '1'='1"])
    assert result["rows"] == [[0]]


@pytest.mark.parametrize("sql, kind", [
    ("DELETE FROM portfolios", "not_allowed"),
    ("DROP TABLE holdings", "not_allowed"),
    ("SELECT 1; DROP TABLE holdings", "not_allowed"),
    ("WITH x AS (SELECT 1) DELETE FROM portfolios", "not_allowed"),
    ("PRAGMA table_info(portfolios)", "not_allowed"),
    ("ATTACH DATABASE 'x.db' AS x", "not_allowed"),
    ("SELECT * FROM no_such_table", "unknown_object"),
    ("SELECT no_such_column FROM portfolios", "unknown_object"),
    ("SELECT FROM WHERE", "syntax"),
    ("", "invalid"),
    (None, "invalid"),
    ("SELECT 1 " + "x" * 6000, "invalid"),
])
def test_unsafe_or_broken_queries_are_rejected_before_running(conn, sql, kind):
    with pytest.raises(QueryError) as err:
        validate_query(conn, sql)
    assert err.value.kind == kind
    assert conn.execute("SELECT COUNT(*) FROM portfolios").fetchone()[0] == 13


@pytest.mark.parametrize("params, kind", [
    (["a", "b"], "parameters"),     # more values than placeholders
    ("High", "invalid"),            # not a list
    ([True], "invalid"),
    ([None], "invalid"),
])
def test_bad_parameters_are_rejected(conn, params, kind):
    with pytest.raises(QueryError) as err:
        run_select(conn, "SELECT ?", params)
    assert err.value.kind == kind


def test_leading_comments_and_trailing_semicolon_are_accepted(conn):
    assert run_select(conn, "-- note\n/* block */ SELECT 1;")["rows"] == [[1]]


def test_slow_query_is_stopped_by_the_timeout(conn):
    started = time.monotonic()
    with pytest.raises(QueryError) as err:
        run_select(conn, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT MAX(x) FROM c",
                   timeout_seconds=1)
    assert err.value.kind == "timeout"
    assert time.monotonic() - started < 5


def test_large_results_are_truncated(conn):
    result = run_select(conn, "SELECT * FROM historical_prices", max_rows=100)
    assert len(result["rows"]) == 100 and result["truncated"]
