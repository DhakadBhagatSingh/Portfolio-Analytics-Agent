from dataclasses import replace

import pytest
from conftest import FakeLLM, exposure, sql, text

from agent import PortfolioAgent, format_response
from llm import LLMError


@pytest.fixture
def make_agent(conn, settings):
    def _make(*decisions, **overrides):
        llm = FakeLLM(*decisions)
        agent = PortfolioAgent(replace(settings, **overrides), conn=conn, llm=llm)
        return agent, llm
    return _make


def test_sql_question_runs_the_query_with_parameters(make_agent):
    agent, _ = make_agent(sql("SELECT SUM(total_aum) FROM portfolios WHERE target_risk_level = ?", ["High"]))
    resp = agent.answer_question("Total AUM of high risk portfolios?")
    assert resp.ok and resp.tool == "sql_query"
    assert resp.result["rows"] == [[85_000_000.0]]


def test_exposure_question_uses_the_calculator(make_agent):
    agent, _ = make_agent(exposure("international equity"))
    resp = agent.answer_question("Sector exposure breakdown for international equity")
    assert resp.ok and resp.result["portfolio_name"] == "International Equity Fund"


def test_failed_sql_is_sent_back_once_for_correction(make_agent):
    agent, llm = make_agent(sql("SELECT portfolio_name FROM portfolio"),
                            sql("SELECT portfolio_name FROM portfolios WHERE status = ?", ["Active"]))
    resp = agent.answer_question("Active portfolios?")
    assert resp.ok and len(resp.result["rows"]) == 10
    assert "no such table: portfolio" in llm.prompts[1]


def test_gives_up_after_the_second_failed_query(make_agent):
    agent, llm = make_agent(sql("DELETE FROM portfolios"), sql("DROP TABLE holdings"))
    resp = agent.answer_question("delete everything")
    assert not resp.ok and "SQL error" in resp.error
    assert len(llm.prompts) == 2
    assert agent.conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 95


def test_text_reply_when_no_tool_fits(make_agent):
    agent, _ = make_agent(text("I can only answer questions about the portfolio data."))
    resp = agent.answer_question("What's the weather?")
    assert resp.ok and resp.tool is None and "portfolio data" in resp.message


@pytest.mark.parametrize("question, message", [
    ("", "Please enter a question"),
    ("   \n\t ", "Please enter a question"),
    (None, "must be text"),
    (42, "must be text"),
    ("x" * 600, "too long"),
])
def test_invalid_questions_never_reach_the_model(make_agent, question, message):
    agent, llm = make_agent()
    resp = agent.answer_question(question)
    assert message in resp.error and llm.prompts == []


def test_repeated_question_is_answered_from_the_cache(make_agent):
    agent, llm = make_agent(sql("SELECT COUNT(*) FROM portfolios"))
    first = agent.answer_question("How many portfolios?")
    second = agent.answer_question("  how many PORTFOLIOS  ")
    assert first.result == second.result and second.cached and not first.cached
    assert len(llm.prompts) == 1


def test_errors_are_not_cached(make_agent):
    agent, llm = make_agent(LLMError("Gemini API error (503): busy", 503), sql("SELECT COUNT(*) FROM portfolios"))
    assert not agent.answer_question("How many portfolios?").ok
    assert agent.answer_question("How many portfolios?").ok
    assert len(llm.prompts) == 2


def test_cache_can_be_bypassed_or_disabled(make_agent):
    agent, llm = make_agent(sql("SELECT 1"), sql("SELECT 1"), cache_max_entries=0)
    agent.answer_question("one")
    agent.answer_question("one")
    assert len(llm.prompts) == 2


def test_bad_tool_arguments_are_handled(make_agent):
    agent, _ = make_agent(sql(None), sql("SELECT ?", "not-a-list"))
    resp = agent.answer_question("anything")
    assert not resp.ok and "SQL error" in resp.error


def test_unknown_tool_is_reported(make_agent):
    from llm import ToolDecision
    agent, _ = make_agent(ToolDecision("delete_everything", {}, None, "fake-model"))
    resp = agent.answer_question("anything")
    assert "unknown tool" in resp.error


def test_unexpected_bug_is_caught_and_reported(make_agent):
    agent, _ = make_agent(ZeroDivisionError("boom"))
    resp = agent.answer_question("anything")
    assert "Something went wrong" in resp.error


def test_format_response_shows_tool_sql_and_answer(make_agent):
    agent, _ = make_agent(sql("SELECT COUNT(*) FROM portfolios WHERE status = ?", ["Active"]))
    output = format_response(agent.answer_question("How many active portfolios?"))
    assert "Tool: sql_query" in output and "Params: ['Active']" in output and "Answer: 10" in output
