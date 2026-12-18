"""Portfolio Analytics Agent and its command-line interface.

The model (Gemini) reads the question and chooses one tool:
  - sql_query(sql, params)              -> read-only SQL with bound parameters
  - exposure_calculator(portfolio_name) -> sector exposure breakdown
The agent checks the model's arguments, runs the tool locally and returns the result.

Usage:
  python agent.py "How many portfolios do we have in total?"
  python agent.py              # interactive mode
  python agent.py -v "..."     # also print the log to the console
"""

import argparse
import logging
import re
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from cache import TTLCache
from config import ConfigError, Settings, setup_logging
from database import QueryError, create_database
from llm import GeminiToolCaller, LLMError
from prompts import build_system_prompt
from tools import ToolError, exposure_calculator, sql_query

logger = logging.getLogger("portfolio_agent.agent")

MAX_SQL_ATTEMPTS = 2                                   # first try + one self-correction
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class InputError(ValueError):
    """The user's question is not usable (empty, too long, not text)."""


@dataclass
class AgentResponse:
    question: str
    tool: Optional[str] = None            # "sql_query", "exposure_calculator" or None
    arguments: dict = field(default_factory=dict)
    result: Optional[dict] = None         # {"columns": [...], "rows": [...], ...}
    message: Optional[str] = None         # text reply when no tool was used
    error: Optional[str] = None
    model: Optional[str] = None           # Gemini model that chose the tool
    cached: bool = False
    request_id: Optional[str] = None
    elapsed_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def clean_question(question, max_chars: int) -> str:
    """Validate and tidy the user's question. Raises InputError."""
    if not isinstance(question, str):
        raise InputError("The question must be text.")
    question = " ".join(_CONTROL_CHARS.sub(" ", question).split())
    if not question:
        raise InputError("Please enter a question.")
    if len(question) > max_chars:
        raise InputError(f"The question is too long ({len(question)} characters). "
                         f"Please keep it under {max_chars}.")
    return question


def cache_key(question: str) -> str:
    """Questions that differ only in case, spacing or trailing punctuation share a cache entry."""
    return question.lower().rstrip("?!. ")


class PortfolioAgent:
    def __init__(self, settings: Optional[Settings] = None,
                 conn: Optional[sqlite3.Connection] = None, llm=None):
        """`llm` is anything with choose_tool(prompt) -> ToolDecision; the default is Gemini."""
        self.settings = settings or Settings.from_env()
        self.conn = conn or create_database()
        self.llm = llm or GeminiToolCaller(self.settings, build_system_prompt(self.conn))
        self.cache = TTLCache(self.settings.cache_max_entries, self.settings.cache_ttl_seconds)
        self._query_limits = {
            "timeout_seconds": self.settings.query_timeout_seconds,
            "max_rows": self.settings.max_result_rows,
            "max_sql_chars": self.settings.max_sql_chars,
        }

    @property
    def models(self) -> list:
        return list(getattr(self.llm, "models", []))

    # -- public ---------------------------------------------------------------

    def answer_question(self, question, use_cache: bool = True) -> AgentResponse:
        request_id = uuid.uuid4().hex[:8]
        started = time.perf_counter()
        try:
            question = clean_question(question, self.settings.max_question_chars)
        except InputError as exc:
            logger.info("[%s] Rejected input: %s", request_id, exc)
            return AgentResponse(question=str(question), error=str(exc), request_id=request_id)

        logger.info("[%s] Question: %s", request_id, question)
        key = cache_key(question)
        cached = self.cache.get(key) if use_cache else None
        if cached is not None:
            cached.cached, cached.request_id = True, request_id
            cached.elapsed_seconds = time.perf_counter() - started
            logger.info("[%s] Answered from cache", request_id)
            return cached

        response = AgentResponse(question=question, request_id=request_id)
        try:
            self._answer(question, response)
        except Exception:  # a bug must not crash the CLI or the app; it is logged with its traceback
            logger.exception("[%s] Unexpected error", request_id)
            response.error = "Something went wrong while answering. The details are in the log file."
        response.elapsed_seconds = time.perf_counter() - started

        if response.ok and use_cache:
            self.cache.set(key, response)
        logger.info("[%s] Done in %.2fs: tool=%s model=%s rows=%s error=%s", request_id,
                    response.elapsed_seconds, response.tool, response.model,
                    len(response.result["rows"]) if response.result else None, response.error)
        return response

    # -- internals ------------------------------------------------------------

    def _answer(self, question: str, response: AgentResponse) -> None:
        rid = response.request_id
        prompt = question
        for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
            try:
                decision = self.llm.choose_tool(prompt)
            except LLMError as exc:
                logger.error("[%s] %s", rid, exc)
                response.error = str(exc)
                return

            response.tool, response.arguments = decision.tool, decision.arguments
            response.model, response.error = decision.model, None
            if decision.tool is None:
                logger.info("[%s] Model replied without a tool", rid)
                response.message = decision.text or "The model returned no answer."
                return

            logger.info("[%s] Attempt %d: %s %s", rid, attempt, decision.tool, decision.arguments)
            try:
                response.result = self._run_tool(decision.tool, decision.arguments)
                return
            except ToolError as exc:
                logger.info("[%s] Tool error: %s", rid, exc)
                response.error = str(exc)
                return
            except QueryError as exc:
                # A rejected or failing query is usually fixable: show the model what went wrong, once.
                logger.warning("[%s] SQL %s (attempt %d): %s", rid, exc.kind, attempt, exc.detail)
                response.error = f"SQL error: {exc.message}"
                prompt = (
                    f"Question: {question}\n\n"
                    f"Your previous SQL query failed.\n"
                    f"SQL: {decision.arguments.get('sql', '')}\n"
                    f"params: {decision.arguments.get('params', [])}\n"
                    f"Error: {exc.message} SQLite said: {exc.detail}\n"
                    "Call sql_query again with a corrected query."
                )

    def _run_tool(self, tool: str, args: dict) -> dict:
        """Check the model's arguments, then run the tool."""
        if tool == "sql_query":
            sql, params = args.get("sql"), args.get("params") or []
            if not isinstance(sql, str):
                raise QueryError("invalid", "The model did not provide a SQL query.")
            return sql_query(self.conn, sql, list(params) if isinstance(params, (list, tuple)) else params,
                             **self._query_limits)
        if tool == "exposure_calculator":
            return exposure_calculator(self.conn, args.get("portfolio_name"))
        raise ToolError(f"The model asked for an unknown tool '{tool}'.")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

MAX_ROWS_SHOWN = 50


def format_response(response: AgentResponse) -> str:
    lines = []
    if response.tool:
        extra = ", cached" if response.cached else ""
        lines.append(f"Tool: {response.tool}  (model: {response.model}{extra})")
    if response.tool == "sql_query" and response.arguments.get("sql"):
        lines.append(f"SQL:    {response.arguments['sql']}")
        if response.arguments.get("params"):
            lines.append(f"Params: {response.arguments['params']}")
    if response.error:
        lines.append(f"Error: {response.error}")
        return "\n".join(lines)
    if response.message:
        lines.append(response.message)
        return "\n".join(lines)

    result = response.result or {}
    if response.tool == "exposure_calculator":
        lines.append(f"Portfolio: {result['portfolio_name']} (id {result['portfolio_id']})")
        lines.append(f"Equities: {result['equity_weight_pct']}% of portfolio, "
                     f"bonds excluded: {result['excluded_bond_weight_pct']}%")
        if result.get("note"):
            lines.append(result["note"])

    columns, rows = result.get("columns", []), result.get("rows", [])
    if not rows:
        if not result.get("note"):
            lines.append("No rows returned.")
    elif len(rows) == 1 and len(columns) == 1:
        lines.append(f"Answer: {rows[0][0]}")
    else:
        lines.append("")
        lines.append(pd.DataFrame(rows[:MAX_ROWS_SHOWN], columns=columns).to_string(index=False))
        if len(rows) > MAX_ROWS_SHOWN:
            lines.append(f"... {len(rows) - MAX_ROWS_SHOWN} more rows")
    if result.get("truncated"):
        lines.append("(Result was cut off at the row limit.)")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about the portfolio data.")
    parser.add_argument("question", nargs="*", help="Question to answer. Omit for interactive mode.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Also print the log to the console.")
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
        setup_logging(settings, verbose=args.verbose)
        agent = PortfolioAgent(settings)
    except (ConfigError, FileNotFoundError, ValueError, LLMError) as exc:
        print(f"Could not start the agent: {exc}", file=sys.stderr)
        return 1

    if args.question:
        response = agent.answer_question(" ".join(args.question))
        print(format_response(response))
        return 0 if response.ok else 2

    print(f"Portfolio agent (models: {', '.join(agent.models)}). Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            print(format_response(agent.answer_question(question)))


if __name__ == "__main__":
    sys.exit(main())
