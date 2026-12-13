"""Test doubles: a fake LLM and a fake Adzuna client, so the graph runs offline and deterministically."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from scout import llm, tools
from scout.config import get_settings
from scout.runner import ScoutRunner
from scout.schemas import (
    BatchExtraction,
    BriefDraft,
    ClarityAssessment,
    ClarifyingQuestion,
    InsightDraft,
    OutlookDraft,
    PostingExtraction,
    SearchPlan,
)

VAGUE_ROLES = {"engineer", "manager"}


def _text(messages) -> str:
    return "\n".join(m.content for m in messages)


class FakeLLM:
    """Stands in for llm.structured(schema).invoke(messages) with simple, readable rules."""

    def __init__(self):
        self.calls: list[str] = []
        self.fail_brief = False
        self.vague_answers_stay_vague = False
        self.extra_variants: list[str] = []
        self.pages = 2

    def structured(self, schema):
        fake = self

        class _R:
            def invoke(self, messages):
                fake.calls.append(schema.__name__)
                return getattr(fake, f"_{schema.__name__}")(_text(messages))

        return _R()

    # ---- one handler per schema
    def _ClarityAssessment(self, text: str) -> ClarityAssessment:
        req = json.loads(re.search(r"Hiring request:\n(\{.*?\n\})", text, re.S).group(1))
        role, loc = req["role"], req["location"]
        answered = "Answers to clarifying questions" in text
        good_answer = answered and "Software" in text and not self.vague_answers_stay_vague
        country = "us" if loc.lower() in {"texas", "austin"} else "in"
        if role.lower() in VAGUE_ROLES and not good_answer:
            return ClarityAssessment(
                is_clear=False,
                ambiguities=["engineering discipline", "city or whole state"],
                questions=[
                    ClarifyingQuestion(id="discipline", question="Which kind of engineer?", options=["Software", "Civil", "Mechanical"]),
                    ClarifyingQuestion(id="area", question="Whole state or one city?", options=["Whole state", "Austin", "Houston"]),
                ],
                resolved_role="Software Engineer", resolved_location=loc, country=country,
            )
        resolved = "Software Engineer" if role.lower() in VAGUE_ROLES else role
        return ClarityAssessment(is_clear=True, resolved_role=resolved, resolved_location=loc, country=country)

    def _SearchPlan(self, text: str) -> SearchPlan:
        if "Current plan:" in text:  # broaden
            old = json.loads(re.search(r"Current plan:\n(\{.*?\n\})", text, re.S).group(1))
            return SearchPlan(**{**old, "max_days_old": min(90, old["max_days_old"] + 30), "rationale": "Widened the date range."})
        role = re.search(r"Role: (.*)", text).group(1)
        where = re.search(r"Location: (.*)", text).group(1)
        country = re.search(r"Country: (.*)", text).group(1)
        return SearchPlan(title_variants=[role, *self.extra_variants], where=where, country=country, max_days_old=30, target_postings=50, rationale="Default plan.")

    def _BatchExtraction(self, text: str) -> BatchExtraction:
        out = []
        for block in text.split("\n\n"):
            pid = re.search(r"posting_id: (\S+)", block).group(1)
            title = re.search(r"title: (.*)", block).group(1)
            skills = re.findall(r"\b(SQL|Postgres|PostgreSQL|Python|Excel|Power BI)\b", block)
            out.append(PostingExtraction(posting_id=pid, is_relevant="Intern" not in title, skills=skills))
        return BatchExtraction(postings=out)

    def _BriefDraft(self, text: str) -> BriefDraft:
        if self.fail_brief:
            raise RuntimeError("model unavailable")
        ids = re.findall(r"^(F\d+) ", text, re.M)
        return BriefDraft(
            summary="A test market. Numbers come from the facts.",
            insights=[InsightDraft(statement=f"Finding based on {i}.", fact_ids=[i]) for i in ids[:4]]
            + [InsightDraft(statement="Made-up finding.", fact_ids=["F999"])],
            recommended_title="Data Analyst",
            outlook=OutlookDraft(rating="Competitive", reason="Many employers, recent postings."),
        )

    # ---- tool-calling model
    def with_tools(self, _tools):
        pages = self.pages

        class _T:
            def invoke(self, messages):
                plan = json.loads(re.search(r"Search plan:\n(\{.*?\n\})", _text(messages), re.S).group(1))
                return AIMessage(content="", tool_calls=[
                    {"name": "search_jobs", "id": f"c{i}", "args": {"title": t, "location": plan["where"], "country": plan["country"], "max_days_old": plan["max_days_old"], "pages": pages}}
                    for i, t in enumerate(plan["title_variants"])
                ])

        return _T()


class FakeAdzuna:
    """Returns `per_window[max_days_old]` postings (default `n`) for any title; can fail on demand."""

    def __init__(self, n: int = 60, per_window: dict | None = None, fail: bool = False):
        self.n, self.per_window, self.fail, self.calls = n, per_window or {}, fail, []

    def search(self, *, title, where, country, max_days_old, page):
        self.calls.append((title, where, max_days_old, page))
        if self.fail:
            raise tools.JobsAPIError("HTTP 503 from Adzuna")
        total = self.per_window.get(max_days_old, self.n)
        start, end = (page - 1) * 50, min(page * 50, total)
        now = datetime.now(timezone.utc)
        results = []
        for i in range(start, end):
            disclosed = i % 2 == 0
            results.append({
                "id": f"{title[:3]}-{max_days_old}-{i}",
                "title": f"{'Senior ' if i % 3 == 0 else ''}{title}{' Intern' if i % 10 == 9 else ''}",
                "company": {"display_name": f"Company {i % 12}"},
                "location": {"display_name": f"{where} zone {i}"},
                "created": (now - timedelta(days=i % 20)).isoformat(),
                "description": "We need SQL and Python. Postgres a plus. Advanced Excel." if i % 4 else "Power BI and PostgreSQL.",
                "salary_min": 600000 + i * 10000 if disclosed else 500000,
                "salary_max": 900000 + i * 10000 if disclosed else 700000,
                "salary_is_predicted": "0" if disclosed else "1",
                "contract_time": "full_time",
            })
        return {"count": total, "results": results}


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    """Tests use the built-in defaults, never the developer's .env tuning (e.g. budget mode)."""
    for k in list(os.environ):
        if k.startswith("SCOUT_"):
            monkeypatch.delenv(k)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(llm, "with_tools", fake.with_tools)
    return fake


@pytest.fixture
def adzuna(monkeypatch):
    client = FakeAdzuna()
    monkeypatch.setattr(tools, "get_client", lambda: client)
    return client


@pytest.fixture
def runner(fake_llm, adzuna):
    return ScoutRunner(store=InMemoryStore())
