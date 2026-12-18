import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config import Settings  # noqa: E402
from database import create_database  # noqa: E402
from llm import ToolDecision  # noqa: E402


@pytest.fixture(scope="session")
def conn():
    """One in-memory database for the whole test run (every query is read-only)."""
    return create_database()


@pytest.fixture
def settings():
    return Settings(gemini_api_key="test-key", api_retry_delays=(5, 15, 30), log_file=None)


class FakeLLM:
    """Stands in for GeminiToolCaller: returns scripted decisions and records the prompts."""

    models = ["fake-model"]

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.prompts = []

    def choose_tool(self, prompt):
        self.prompts.append(prompt)
        item = self.decisions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def sql(query, params=None):
    args = {"sql": query}
    if params is not None:
        args["params"] = params
    return ToolDecision("sql_query", args, None, "fake-model")


def exposure(name):
    return ToolDecision("exposure_calculator", {"portfolio_name": name}, None, "fake-model")


def text(message):
    return ToolDecision(None, {}, message, "fake-model")
