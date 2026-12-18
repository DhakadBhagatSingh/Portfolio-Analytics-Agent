"""Streamlit interface for the portfolio agent.

Run with:  streamlit run app.py
"""

import json

import altair as alt
import pandas as pd
import streamlit as st

from agent import AgentResponse, PortfolioAgent
from config import ConfigError, Settings, setup_logging
from evaluate import DEFAULT_DATASET, DatasetError, load_dataset, run_evaluation, summarize
from llm import LLMError

BAR_COLOR = "#257de0"

st.set_page_config(page_title="Portfolio Analytics Agent", layout="wide")


@st.cache_resource(show_spinner="Loading the database...")
def load_agent() -> PortfolioAgent:
    """One agent (database, model client, cache) shared by all browser sessions."""
    settings = Settings.from_env()
    setup_logging(settings)
    return PortfolioAgent(settings)


@st.cache_data
def example_questions() -> list:
    try:
        return [q["question"] for q in load_dataset(DEFAULT_DATASET)]
    except DatasetError:
        return []


def exposure_chart(df: pd.DataFrame) -> alt.Chart:
    base = alt.Chart(df).encode(
        y=alt.Y("sector:N", sort="-x", title=None),
        x=alt.X("exposure_pct:Q", title="Share of equity holdings (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("sector:N", title="Sector"),
                 alt.Tooltip("exposure_pct:Q", title="Share of equities (%)", format=".2f"),
                 alt.Tooltip("portfolio_weight_pct:Q", title="Share of portfolio (%)", format=".2f")],
    )
    bars = base.mark_bar(color=BAR_COLOR, size=22, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("exposure_pct:Q", format=".1f"))
    return (bars + labels).properties(height=alt.Step(34))  # 34px per sector, whatever the count


def format_value(value) -> str:
    """85000000.0 -> '85,000,000'; 0.5 -> '0.5'; text unchanged."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def show_response(resp: AgentResponse) -> None:
    if resp.error:
        st.error(resp.error)
    elif resp.message:
        st.info(resp.message)

    if resp.tool:
        details = [f"Tool: `{resp.tool}`", f"model: `{resp.model}`", f"{resp.elapsed_seconds:.1f}s"]
        if resp.cached:
            details.append("from cache")
        st.caption(" · ".join(details))
    if resp.tool == "sql_query" and resp.arguments.get("sql"):
        with st.expander("SQL"):
            st.code(resp.arguments["sql"], language="sql")
            if resp.arguments.get("params"):
                st.write("Parameters:", resp.arguments["params"])

    result = resp.result
    if resp.error or not result:
        return
    df = pd.DataFrame(result["rows"], columns=result["columns"])

    if resp.tool == "exposure_calculator":
        st.markdown(f"**{result['portfolio_name']}**")
        c1, c2 = st.columns(2)
        c1.metric("Equities in portfolio", f"{result['equity_weight_pct']}%")
        c2.metric("Bonds excluded", f"{result['excluded_bond_weight_pct']}%")
        if result.get("note"):
            st.info(result["note"])
        if not df.empty:
            st.altair_chart(exposure_chart(df))
            st.dataframe(df, hide_index=True)
        return

    if df.empty:
        st.write("No rows returned.")
    elif df.shape == (1, 1):
        st.metric(str(df.columns[0]), format_value(df.iat[0, 0]))
    else:
        st.dataframe(df, hide_index=True)
    if result.get("truncated"):
        st.warning("The result was cut off at the row limit.")


def ask_tab(agent: PortfolioAgent) -> None:
    history = st.session_state.setdefault("history", [])
    for resp in history:
        with st.chat_message("user"):
            st.write(resp.question)
        with st.chat_message("assistant"):
            show_response(resp)

    typed = st.chat_input("Ask about the portfolios...")  # always drawn, so the box never disappears
    question = st.session_state.pop("pending_question", None) or typed
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = agent.answer_question(question)
            show_response(resp)
        history.append(resp)


def evaluate_tab(agent: PortfolioAgent) -> None:
    st.write("Runs every question in `ground_truth_dataset.json` through the agent (without the cache) "
             "and compares the results with the expected ones.")
    if st.button("Run evaluation", type="primary"):
        try:
            questions = load_dataset(DEFAULT_DATASET)
        except DatasetError as exc:
            st.error(str(exc))
            return
        progress = st.progress(0.0, text="Starting...")
        records = run_evaluation(agent, questions, on_result=lambda i, r: progress.progress(
            i / len(questions), text=f"Question {i} of {len(questions)}"))
        progress.empty()
        st.session_state["evaluation"] = {"records": records, "summary": summarize(records)}

    evaluation = st.session_state.get("evaluation")
    if not evaluation:
        return
    summary, records = evaluation["summary"], evaluation["records"]

    cols = st.columns(1 + len(summary["by_type"]))
    groups = [("Overall", summary["overall"])] + list(summary["by_type"].items())
    for col, (name, g) in zip(cols, groups):
        partial = f" · {g['partial']} partial" if g["partial"] else ""
        col.metric(name, f"{g['passed']}/{g['total']} ({g['accuracy']:.0%})")
        if partial:
            col.caption(partial.strip(" ·"))

    table = pd.DataFrame([{
        "Q": r["id"], "status": r["status"].upper(), "type": r["type"], "difficulty": r["difficulty"],
        "tool": r.get("agent_tool"), "model": r.get("agent_model"), "reason": r["reason"],
    } for r in records])
    st.dataframe(table, hide_index=True)

    for r in records:
        with st.expander(f"Q{r['id']} [{r['status'].upper()}] {r['question']}"):
            st.write(r["reason"])
            if (r.get("agent_arguments") or {}).get("sql"):
                st.code(r["agent_arguments"]["sql"], language="sql")
            left, right = st.columns(2)
            for col, label, key in ((left, "Expected", "expected"), (right, "Agent", "actual")):
                col.caption(label)
                res = r.get(key)
                if res:
                    col.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True)
                else:
                    col.write("(none)")

    st.download_button("Download report (JSON)", json.dumps(evaluation, indent=2, default=str),
                       file_name="evaluation_report.json", mime="application/json")


def main() -> None:
    st.title("Portfolio Analytics Agent")
    try:
        agent = load_agent()
    except (ConfigError, LLMError, FileNotFoundError, ValueError) as exc:
        st.error(f"Could not start the agent: {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Example questions")
        for i, q in enumerate(example_questions()):
            if st.button(q, key=f"example_{i}"):
                st.session_state["pending_question"] = q

    ask, evaluate = st.tabs(["Ask", "Evaluate"])
    with ask:
        ask_tab(agent)
    with evaluate:
        evaluate_tab(agent)

    # Drawn after the question has been answered, so the cache numbers are current.
    with st.sidebar:
        st.divider()
        st.caption("Models (main first, then fallbacks)")
        st.code("\n".join(agent.models), language=None)
        st.caption(f"Cache: {len(agent.cache)} answers · {agent.cache.hits} hits · {agent.cache.misses} misses")
        if st.button("Clear cache and chat"):
            agent.cache.clear()
            st.session_state["history"] = []
            st.rerun()


main()
