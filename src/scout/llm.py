"""Model factory.

Nodes never build models themselves; they call `structured()` or `with_tools()`. That keeps
provider choice in one place (SCOUT_MODEL in .env) and lets the tests swap in fake models.

Robustness: every structured call is retried on failure (malformed output raises a validation
error, which triggers the retry), and if the primary model still fails we fall back to a second
model (SCOUT_FALLBACK_MODEL).
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from .config import get_settings


@lru_cache(maxsize=4)
def _model(name: str) -> BaseChatModel:
    # temperature 0: the same request gives (nearly) the same searches and verdicts, which also
    # lets repeat runs hit the API cache. Set SCOUT_TEMPERATURE="" for models that reject it.
    temp = os.getenv("SCOUT_TEMPERATURE", "0")
    kwargs = {"temperature": float(temp)} if temp else {}
    return init_chat_model(name, timeout=60, max_retries=2, **kwargs)


def structured(schema: type[BaseModel]) -> Runnable:
    """A runnable that returns an instance of `schema`, with retry + fallback model."""
    s = get_settings()
    primary = _model(s.model).with_structured_output(schema, method="function_calling")
    runnable = primary.with_retry(stop_after_attempt=2)
    if s.fallback_model and s.fallback_model != s.model:
        backup = _model(s.fallback_model).with_structured_output(schema, method="function_calling")
        runnable = runnable.with_fallbacks([backup.with_retry(stop_after_attempt=2)])
    return runnable


def with_tools(tools: list) -> Runnable:
    """The primary model with tools bound, so it can decide which tool calls to make."""
    return _model(get_settings().model).bind_tools(tools)
