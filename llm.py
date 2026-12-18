"""Gemini wrapper: asks the model which tool to call, with model fallback and retries.

The agent only depends on `choose_tool(prompt) -> ToolDecision`, so tests can pass in a
fake object with the same method and run without network access or an API key.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx
from google import genai
from google.genai import errors, types

from config import Settings

logger = logging.getLogger("portfolio_agent.llm")

RETRYABLE_STATUS = {429, 500, 502, 503, 504}

TOOL_DECLARATIONS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="sql_query",
        description=(
            "Run one read-only SQLite SELECT query against the portfolio database. "
            "Use for every question that is not a sector exposure breakdown of a single portfolio."
        ),
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "sql": types.Schema(
                    type="STRING",
                    description="A single SQLite SELECT statement. Use ? placeholders for text values."),
                "params": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                    description="Values for the ? placeholders, in order. Empty list if there are none."),
            },
            required=["sql"],
        ),
    ),
    types.FunctionDeclaration(
        name="exposure_calculator",
        description=(
            "Calculate the sector exposures (percentage per sector) of one portfolio from its "
            "holdings' weights, ignoring bonds. Use when the question asks for the sector "
            "exposure, sector breakdown or sector allocation of a specific portfolio."
        ),
        parameters=types.Schema(
            type="OBJECT",
            properties={"portfolio_name": types.Schema(
                type="STRING", description="Exact portfolio name from the list of portfolio names.")},
            required=["portfolio_name"],
        ),
    ),
])


class LLMError(Exception):
    """The model could not be reached or refused the request."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


@dataclass
class ToolDecision:
    tool: Optional[str]                  # tool name, or None for a text-only reply
    arguments: dict = field(default_factory=dict)
    text: Optional[str] = None
    model: Optional[str] = None


class GeminiToolCaller:
    def __init__(self, settings: Settings, system_prompt: str, sleep=time.sleep):
        self.primary_model = settings.model
        self.models = [settings.model] + [m for m in settings.fallback_models if m != settings.model]
        self.retry_delays = tuple(settings.api_retry_delays)
        self._sleep = sleep
        self._models_lock = threading.Lock()
        self.client = genai.Client(
            api_key=settings.require_api_key(),
            http_options=types.HttpOptions(timeout=settings.api_timeout_seconds * 1000),
        )
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[TOOL_DECLARATIONS],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="AUTO")),
        )

    def choose_tool(self, prompt: str) -> ToolDecision:
        response, model = self._generate(prompt)
        calls = response.function_calls or []
        if calls:
            if len(calls) > 1:
                logger.warning("Model returned %d tool calls; using the first", len(calls))
            return ToolDecision(calls[0].name, dict(calls[0].args or {}), None, model)
        try:
            text = response.text
        except ValueError:  # no text parts, e.g. a blocked response
            text = None
        return ToolDecision(None, {}, (text or "").strip() or None, model)

    def _generate(self, prompt: str):
        """Try each model in order. On overload (503), quota (429) or a network error,
        move to the next model at once; when all are busy, wait and go round again.
        Errors that retrying cannot fix (bad key, bad request) are raised immediately."""
        last_error = None
        for delay in (0, *self.retry_delays):
            if delay:
                logger.warning("All models busy (%s); retrying in %ss", last_error, delay)
                self._sleep(delay)
            for model in list(self.models):
                started = time.perf_counter()
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=prompt, config=self.config)
                except errors.APIError as exc:
                    if exc.code == 404 and self._drop_model(model):
                        continue
                    if exc.code not in RETRYABLE_STATUS:
                        raise LLMError(f"Gemini API error ({exc.code}): {exc.message or exc}", exc.code) from exc
                    logger.warning("Gemini error %s on %s", exc.code, model)
                    last_error = LLMError(f"Gemini API error ({exc.code}): {exc.message or exc}", exc.code)
                    continue
                except httpx.TransportError as exc:  # connection problems, timeouts
                    logger.warning("Network error on %s: %s", model, exc)
                    last_error = LLMError(f"Could not reach Gemini: {exc}")
                    continue
                logger.info("Gemini %s answered in %.1fs%s", model, time.perf_counter() - started,
                            "" if model == self.primary_model else " (fallback)")
                return response, model
        raise last_error or LLMError("No Gemini model was available.")

    def _drop_model(self, model: str) -> bool:
        """Remove a model name the API does not know (renamed or retired). Never the last one."""
        with self._models_lock:
            if model in self.models and len(self.models) > 1:
                self.models.remove(model)
                logger.warning("Model %s not found; removed it from the model list", model)
                return True
        return False
