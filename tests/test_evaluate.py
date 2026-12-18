import json
from dataclasses import replace

import pytest
from conftest import FakeLLM, exposure, sql, text

from agent import PortfolioAgent
from config import PROJECT_DIR
from evaluate import DatasetError, compare_results, evaluate_question, load_dataset, summarize
from tools import sql_query

QUESTIONS = {q["id"]: q for q in load_dataset(PROJECT_DIR / "ground_truth_dataset.json")}


def gt(conn, qid):
    return sql_query(conn, QUESTIONS[qid]["ground_truth"]["sql_query"])


@pytest.mark.parametrize("qid, agent_sql, status", [
    (1, "SELECT COUNT(portfolio_id) AS total FROM portfolios", "pass"),                     # different alias
    (1, "SELECT COUNT(*) FROM portfolios WHERE status = 'Active'", "fail"),                 # wrong number
    (3, "SELECT company_name, symbol, security_id FROM securities WHERE sector_id = 1 ORDER BY symbol", "pass"),
    (3, "SELECT company_name FROM securities WHERE sector_id = 1", "partial"),              # symbol missing
    (3, "SELECT symbol, company_name FROM securities WHERE asset_type = 'Stock'", "fail"),  # too many rows
    (5, "SELECT h.holding_id, s.symbol, s.company_name, h.quantity, h.cost_basis FROM holdings h "
        "JOIN securities s USING (security_id) WHERE h.portfolio_id = 1 ORDER BY h.cost_basis LIMIT 5", "fail"),
    (6, "SELECT x.sector_name, ROUND(AVG(s.current_price), 2) FROM securities s "
        "JOIN sectors x USING (sector_id) GROUP BY 1", "pass"),                             # rounded, unordered
    (6, "SELECT x.sector_name, AVG(s.current_price) FROM sectors x "
        "LEFT JOIN securities s USING (sector_id) GROUP BY 1", "fail"),                     # empty sectors added
    (7, "WITH t AS (SELECT h.portfolio_id, SUM(h.quantity * s.current_price) v, SUM(CASE WHEN s.sector_id = 1 "
        "THEN h.quantity * s.current_price END) tv FROM holdings h JOIN securities s USING (security_id) "
        "GROUP BY 1) SELECT p.portfolio_name, tv, v, tv * 100.0 / v FROM t JOIN portfolios p "
        "USING (portfolio_id) WHERE tv IS NOT NULL", "pass"),                               # different SQL
])
def test_comparison_rules(conn, qid, agent_sql, status):
    assert compare_results(gt(conn, qid), sql_query(conn, agent_sql))[0] == status


def test_fraction_instead_of_percentage_fails(conn):
    expected = {"columns": ["pct"], "rows": [[47.2]]}
    assert compare_results(expected, {"columns": ["x"], "rows": [[0.472]]})[0] == "fail"


@pytest.fixture
def agent_with(conn, settings):
    return lambda *d: PortfolioAgent(replace(settings, log_file=None), conn=conn, llm=FakeLLM(*d))


def test_evaluate_question_pass_and_wrong_tool(agent_with):
    record = evaluate_question(agent_with(exposure("Tech Innovation Fund")), QUESTIONS[9])
    assert record["status"] == "pass"
    record = evaluate_question(agent_with(text("cannot answer")), QUESTIONS[8])
    assert record["status"] == "fail" and "wrong tool" in record["reason"]


def test_evaluate_question_wrong_portfolio(agent_with):
    record = evaluate_question(agent_with(exposure("Growth Equity Fund")), QUESTIONS[10])
    assert record["status"] == "fail" and "wrong portfolio" in record["reason"]


def test_summary_counts(agent_with):
    records = [evaluate_question(agent_with(sql("SELECT COUNT(*) FROM portfolios")), QUESTIONS[1]),
               evaluate_question(agent_with(sql("SELECT 1")), QUESTIONS[4])]
    summary = summarize(records)
    assert summary["overall"] == {"passed": 1, "partial": 0, "total": 2, "accuracy": 0.5}
    assert summary["by_difficulty"]["easy"]["passed"] == 1


@pytest.mark.parametrize("content, message", [
    ("not json", "not valid JSON"),
    (json.dumps({"questions": []}), "non-empty"),
    (json.dumps({"questions": [{"id": 1, "type": "text2sql", "question": "q"}]}), "missing 'ground_truth'"),
    (json.dumps({"questions": [{"id": 1, "type": "other", "question": "q", "ground_truth": {}}]}), "unknown type"),
    (json.dumps({"questions": [{"id": 1, "type": "text2sql", "question": "q", "ground_truth": {}}]}), "sql_query"),
])
def test_bad_dataset_is_rejected(tmp_path, content, message):
    path = tmp_path / "dataset.json"
    path.write_text(content)
    with pytest.raises(DatasetError, match=message):
        load_dataset(path)
