"""Model fallback and retry logic, using real google-genai response and error objects."""

from dataclasses import replace

import httpx
import pytest
from google.genai import errors, types

from llm import GeminiToolCaller, LLMError

MAIN, FB1, FB2 = "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"


def tool_call_response():
    part = types.Part(function_call=types.FunctionCall(name="sql_query", args={"sql": "SELECT 1"}))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))])


def busy():
    return errors.ServerError(503, {"error": {"message": "This model is currently experiencing high demand."}})


def quota():
    return errors.ClientError(429, {"error": {"message": "quota exceeded"}})


def not_found():
    return errors.ClientError(404, {"error": {"message": "model not found"}})


def bad_key():
    return errors.ClientError(400, {"error": {"message": "API key not valid"}})


def make_caller(settings, behaviour, **overrides):
    """behaviour: model -> list of outcomes ("ok" or an error factory); the last one repeats."""
    sleeps, calls, counters = [], [], {}
    caller = GeminiToolCaller(replace(settings, **overrides), "system prompt", sleep=sleeps.append)

    def fake_generate(model, contents, config):
        calls.append(model)
        outcomes = behaviour.get(model, ["ok"])
        i = counters.get(model, 0)
        counters[model] = i + 1
        outcome = outcomes[min(i, len(outcomes) - 1)]
        if outcome == "ok":
            return tool_call_response()
        raise outcome()

    caller.client.models.generate_content = fake_generate
    return caller, calls, sleeps


def test_main_model_answers_normally(settings):
    caller, calls, sleeps = make_caller(settings, {})
    decision = caller.choose_tool("q")
    assert decision.tool == "sql_query" and decision.model == MAIN and calls == [MAIN] and not sleeps


def test_busy_main_model_falls_back_without_waiting(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy]})
    assert caller.choose_tool("q").model == FB1 and not sleeps


def test_quota_on_first_fallback_moves_to_the_second(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy], FB1: [quota]})
    assert caller.choose_tool("q").model == FB2 and calls == [MAIN, FB1, FB2] and not sleeps


def test_network_error_also_falls_back(settings):
    def network_down():
        return httpx.ConnectError("connection refused")
    caller, calls, sleeps = make_caller(settings, {MAIN: [network_down]})
    assert caller.choose_tool("q").model == FB1


def test_waits_only_when_every_model_is_busy(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy, "ok"], FB1: [busy], FB2: [busy]})
    assert caller.choose_tool("q").model == MAIN and sleeps == [5]


def test_clear_error_when_everything_stays_busy(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy], FB1: [busy], FB2: [busy]})
    with pytest.raises(LLMError, match="503") as err:
        caller.choose_tool("q")
    assert err.value.status == 503 and sleeps == [5, 15, 30] and len(calls) == 12


def test_unknown_model_name_is_dropped(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy], FB1: [not_found]})
    assert caller.choose_tool("q").model == FB2 and FB1 not in caller.models


def test_invalid_key_fails_at_once(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [bad_key]})
    with pytest.raises(LLMError, match="400"):
        caller.choose_tool("q")
    assert calls == [MAIN] and not sleeps


def test_fallback_can_be_switched_off(settings):
    caller, calls, sleeps = make_caller(settings, {MAIN: [busy]}, fallback_models=())
    with pytest.raises(LLMError):
        caller.choose_tool("q")
    assert calls == [MAIN] * 4


def test_missing_api_key_is_a_config_error(settings):
    from config import ConfigError
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        GeminiToolCaller(replace(settings, gemini_api_key=None), "system prompt")
