"""Settings (read from environment variables / .env) and logging setup.

Everything tunable lives here, so the CLI, the evaluator and the Streamlit app
all behave the same way.
"""

import logging
import os
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
LOGGER_NAME = "portfolio_agent"


class ConfigError(ValueError):
    """A setting is missing or has an invalid value."""


def _int_env(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got '{raw}'.") from None
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {value}.")
    return value


def _list_env(name: str, default: str) -> Tuple[str, ...]:
    raw = os.getenv(name, default)  # an empty value means "none"
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    gemini_api_key: Optional[str] = None
    model: str = "gemini-3.6-flash"
    # Tried in order when the main model is overloaded (503) or out of quota (429).
    fallback_models: Tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
    api_retry_delays: Tuple[int, ...] = (5, 15, 30)   # seconds, used when every model is busy
    api_timeout_seconds: int = 60
    max_question_chars: int = 500
    max_sql_chars: int = 5000
    query_timeout_seconds: int = 10
    max_result_rows: int = 10_000
    cache_max_entries: int = 256                      # 0 turns the cache off
    cache_ttl_seconds: int = 3600
    log_level: str = "INFO"
    log_file: Optional[Path] = PROJECT_DIR / "logs" / "agent.log"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ConfigError(f"LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, got '{level}'.")
        log_file = os.getenv("LOG_FILE")
        return cls(
            gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
            model=(os.getenv("GEMINI_MODEL") or "").strip() or cls.model,
            fallback_models=_list_env("GEMINI_FALLBACK_MODELS", ",".join(cls.fallback_models)),
            max_question_chars=_int_env("MAX_QUESTION_CHARS", cls.max_question_chars, 10),
            query_timeout_seconds=_int_env("QUERY_TIMEOUT_SECONDS", cls.query_timeout_seconds, 1),
            max_result_rows=_int_env("MAX_RESULT_ROWS", cls.max_result_rows, 1),
            cache_max_entries=_int_env("CACHE_MAX_ENTRIES", cls.cache_max_entries, 0),
            cache_ttl_seconds=_int_env("CACHE_TTL_SECONDS", cls.cache_ttl_seconds, 1),
            log_level=level,
            log_file=Path(log_file) if log_file else cls.log_file,
        )

    def require_api_key(self) -> str:
        if not self.gemini_api_key:
            raise ConfigError("GEMINI_API_KEY is not set. Add it to a .env file or your environment.")
        return self.gemini_api_key


def setup_logging(settings: Settings, verbose: bool = False) -> None:
    """Log everything at settings.log_level to a rotating file, and warnings
    (or everything, with verbose) to the console. Safe to call more than once."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # keep our records out of other libraries' handlers (e.g. Streamlit)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if settings.log_file:
        try:
            settings.log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                settings.log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not open log file %s (%s); logging to console only.", settings.log_file, exc)
        else:
            file_handler.setLevel(settings.log_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
