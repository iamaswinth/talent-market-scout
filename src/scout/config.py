"""Runtime settings, read once from environment variables (.env is loaded automatically)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# Countries the Adzuna API serves, and the currency it reports salaries in for each.
COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

# Approximate units of each currency per 1 USD. Used ONLY to show a salary band in the
# user's preferred currency when it differs from the market's currency; the brief always
# states that the conversion is approximate. Override with SCOUT_FX_RATES='{"INR": 85}'.
DEFAULT_FX_PER_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 85.0, "AUD": 1.52, "CAD": 1.37,
    "CHF": 0.88, "NZD": 1.68, "SGD": 1.34, "ZAR": 18.2, "BRL": 5.6, "MXN": 18.5, "PLN": 3.95,
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    model: str = "openai:gpt-4.1-mini"
    fallback_model: str | None = "openai:gpt-4o-mini"
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None
    # "Enough postings?" threshold: relevant postings needed before we stop broadening.
    min_postings: int = 30
    max_fetch_retries: int = 2          # spec: broaden at most twice
    max_clarify_rounds: int = 2          # ask, and ask once more if the answer was vague
    max_tool_calls_per_fetch: int = 6    # cap on search_jobs calls the model may make per attempt
    max_pages_per_call: int = 4          # 50 results per page
    batch_size: int = 25                 # postings per LLM analysis batch
    max_postings_analysed: int = 600     # hard cap so a huge market can't blow up cost
    http_timeout: float = 15.0
    cache_dir: str = ".data/adzuna_cache"
    cache_hours: float = 24.0            # reuse identical API responses for this long (0 = off)
    store_path: str = ".data/store.sqlite"
    fx_per_usd: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FX_PER_USD))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    fx = dict(DEFAULT_FX_PER_USD)
    if raw := os.getenv("SCOUT_FX_RATES"):
        try:
            fx.update({k.upper(): float(v) for k, v in json.loads(raw).items()})
        except (ValueError, AttributeError):
            pass
    return Settings(
        model=os.getenv("SCOUT_MODEL", Settings.model),
        fallback_model=os.getenv("SCOUT_FALLBACK_MODEL", Settings.fallback_model) or None,
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        min_postings=_int("SCOUT_MIN_POSTINGS", Settings.min_postings),
        max_fetch_retries=_int("SCOUT_MAX_FETCH_RETRIES", Settings.max_fetch_retries),
        max_tool_calls_per_fetch=_int("SCOUT_MAX_TOOL_CALLS", Settings.max_tool_calls_per_fetch),
        max_pages_per_call=_int("SCOUT_MAX_PAGES_PER_CALL", Settings.max_pages_per_call),
        cache_hours=float(os.getenv("SCOUT_CACHE_HOURS", Settings.cache_hours)),
        batch_size=_int("SCOUT_BATCH_SIZE", Settings.batch_size),
        max_postings_analysed=_int("SCOUT_MAX_POSTINGS", Settings.max_postings_analysed),
        store_path=os.getenv("SCOUT_STORE_PATH", Settings.store_path),
        fx_per_usd=fx,
    )
