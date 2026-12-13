"""The Adzuna jobs API, exposed to the model as a LangChain tool.

`search_jobs` returns two things (response_format="content_and_artifact"):
* content  - a short text summary the model reads (it doesn't need 100 raw postings),
* artifact - {"postings": [...], "total_available": n}: the normalised postings, which code keeps
  and analyses, and how many postings Adzuna says match in total (we may fetch only a sample).

Failures never raise into the graph: rate limits and timeouts are retried with exponential
backoff, and anything still failing comes back as an "ERROR: ..." summary with no postings,
so the graph can broaden, retry, or finish with what it has.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import COUNTRY_CURRENCY, get_settings

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50


class JobsAPIError(Exception):
    pass


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 500, 502, 503, 504)


class AdzunaClient:
    """Thin Adzuna client with retries and an on-disk response cache.

    The cache (default 24 h) means re-running the same request, e.g. while testing or
    demoing, costs no API calls. Keys are never part of the cache key or the cached file.
    """

    live_calls = 0  # API calls actually made by this process (cache hits excluded)

    def __init__(self, app_id: str | None, app_key: str | None, timeout: float = 15.0,
                 cache_dir: str | None = None, cache_hours: float = 24):
        if not app_id or not app_key:
            raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")
        self.app_id, self.app_key, self.timeout = app_id, app_key, timeout
        self.cache_dir = Path(cache_dir) if cache_dir and cache_hours > 0 else None
        self.cache_seconds = cache_hours * 3600

    def _cache_path(self, url: str, params: dict) -> Path | None:
        if not self.cache_dir:
            return None
        public = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
        digest = hashlib.sha256(json.dumps([url, public], sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    @retry(
        retry=retry_if_exception(_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get(self, url: str, params: dict[str, Any]) -> dict:
        resp = httpx.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def search(self, *, title: str, where: str, country: str, max_days_old: int, page: int) -> dict:
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": RESULTS_PER_PAGE,
            # Match the words in the job TITLE only, so "Data Analyst" doesn't match every job
            # whose description mentions data. Our own title filter tightens it further.
            "title_only": title,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        if where:  # empty => whole country
            params["where"] = where
        url = BASE_URL.format(country=country, page=page)
        cache = self._cache_path(url, params)
        if cache and cache.exists() and time.time() - cache.stat().st_mtime < self.cache_seconds:
            return json.loads(cache.read_text())
        try:
            data = self._get(url, params)
            AdzunaClient.live_calls += 1
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data))
            return data
        except httpx.HTTPStatusError as e:
            raise JobsAPIError(f"HTTP {e.response.status_code} from Adzuna") from e
        except httpx.HTTPError as e:
            raise JobsAPIError(f"{type(e).__name__} calling Adzuna") from e


def get_client() -> AdzunaClient:
    """Indirection so tests can replace the real client."""
    s = get_settings()
    return AdzunaClient(s.adzuna_app_id, s.adzuna_app_key, s.http_timeout, s.cache_dir, s.cache_hours)


_TAGS = re.compile(r"<[^>]+>")


def normalise_posting(raw: dict, country: str) -> dict:
    """Flatten one Adzuna result into the fields the agent uses."""

    def num(x: Any) -> float | None:
        try:
            v = float(x)
            return v if v > 0 else None
        except (TypeError, ValueError):
            return None

    return {
        "id": str(raw.get("id", "")),
        "title": _TAGS.sub("", raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip() or None,
        "location": ((raw.get("location") or {}).get("display_name") or "").strip() or None,
        "created": raw.get("created"),
        "description": _TAGS.sub("", raw.get("description") or "").strip(),
        "salary_min": num(raw.get("salary_min")),
        "salary_max": num(raw.get("salary_max")),
        # Adzuna fills in an *estimated* salary when the employer didn't publish one.
        # We must not count those as disclosed pay.
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "contract_type": raw.get("contract_type"),
        "category": (raw.get("category") or {}).get("label"),
        "url": raw.get("redirect_url"),
        "country": country,
        "currency": COUNTRY_CURRENCY.get(country, "USD"),
    }


@tool(response_format="content_and_artifact")
def search_jobs(title: str, location: str, country: str, max_days_old: int = 30, pages: int = 2) -> tuple[str, dict]:
    """Search live job postings on Adzuna for ONE job title in ONE location.

    Call it once per title variant. Results are matched on the job title and sorted newest first.

    Args:
        title: A single job title as employers write it, e.g. "Data Analyst". Not a list.
        location: City, region or state within the country, e.g. "Bangalore" or "Texas".
        country: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        max_days_old: Only return postings from the last N days (1-90).
        pages: Pages of 50 results to fetch (1-4). Use more pages for common roles.
    """
    s = get_settings()
    country = country.lower().strip()
    if country not in COUNTRY_CURRENCY:
        return f"ERROR: country '{country}' is not supported by Adzuna", _artifact([])
    pages = max(1, min(int(pages), s.max_pages_per_call))
    max_days_old = max(1, min(int(max_days_old), 90))

    try:
        client = get_client()
    except JobsAPIError as e:
        return f"ERROR: {e}", _artifact([])

    postings: list[dict] = []
    total_available = 0
    for page in range(1, pages + 1):
        try:
            data = client.search(title=title, where=location, country=country, max_days_old=max_days_old, page=page)
        except JobsAPIError as e:
            if postings:  # keep what earlier pages returned
                return (f"PARTIAL: {len(postings)} postings for '{title}' in {location} before error: {e}",
                        _artifact(postings, total_available))
            return f"ERROR: {e}", _artifact([])
        total_available = int(data.get("count") or 0)
        results = data.get("results") or []
        postings.extend(normalise_posting(r, country) for r in results)
        if len(results) < RESULTS_PER_PAGE:
            break

    return (
        f"{len(postings)} postings fetched for '{title}' in {location} ({country}), "
        f"{total_available} available in the last {max_days_old} days.",
        _artifact(postings, total_available),
    )


def _artifact(postings: list[dict], total_available: int | None = None) -> dict:
    return {"postings": postings, "total_available": total_available}


# ---------------------------------------------------------------- helpers used by the fetch node


def dedupe(postings: list[dict]) -> list[dict]:
    """Drop exact duplicates (same Adzuna id) and reposts (same title + company + location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    out: list[dict] = []
    for p in sorted(postings, key=lambda p: p.get("created") or "", reverse=True):  # keep the newest
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))
        if p["id"] in seen_ids or (key[1] and key in seen_keys):
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


_STOP = {"and", "or", "of", "the", "a", "an", "for", "in", "with", "to", "senior", "junior", "lead", "sr", "jr"}


def _tokens(s: str) -> set[str]:
    return {t.rstrip("s") for t in _norm(s).split() if t and t not in _STOP}


def title_matches(title: str, variants: list[str]) -> bool:
    """Cheap relevance filter: every meaningful word of some variant appears in the posting title.

    Seniority words are ignored, so "Senior Data Analyst" matches the variant "Data Analyst".
    The LLM makes the final relevance call later; this just keeps obvious noise out.
    """
    tt = _tokens(title)
    return any((vt := _tokens(v)) and vt <= tt for v in variants)


def age_days(created: str | None, now: datetime | None = None) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, ((now or datetime.now(timezone.utc)) - dt).total_seconds() / 86400)
