"""The graph's typed state, and the per-run context.

Every node reads the state and returns only the fields it changes. Fields annotated with
`operator.add` are *append-only logs*: an update is added to the list instead of replacing it.
That matters for two reasons: the run notes grow as the run progresses, and the parallel
analysis batches (Send API) all write to `batch_results` at once without overwriting each other.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ---------------------------------------------------
    request: dict                 # HiringRequest as a dict (role, location, seniority, work_mode, currency, notes)
    review_plan: bool             # True => pause so the user can approve/edit the search plan
    currency: str | None          # currency the user wants pay shown in (request, or remembered via Store)

    # --- Step 2: clarify (human-in-the-loop) --------------------------------
    assessment: dict              # latest ClarityAssessment
    clarify_rounds: int           # how many times we've paused to ask (capped by settings)
    clarifications: Annotated[list[dict], operator.add]   # [{question, answer, round}]

    # --- Step 3: plan + fetch ------------------------------------------------
    search_plan: dict             # current SearchPlan (may be edited by the user or broadened)
    plan_history: Annotated[list[dict], operator.add]     # every plan used, in order
    postings: list[dict]          # all fetched postings, normalised and de-duplicated
    postings_fetched_raw: int     # total rows the API returned before de-duplication
    matched_count: int            # postings whose title matches the plan (the "enough?" number)
    fetch_attempts: int           # 1 = first fetch, 2-3 = after broadening
    search_log: Annotated[list[dict], operator.add]       # one entry per tool call

    # --- Step 4: analyse -----------------------------------------------------
    analysis_postings: list[dict]  # the subset sent to the LLM, split into batches
    batch_results: Annotated[list[dict], operator.add]    # written in parallel by analyse_batch
    market_stats: dict             # numbers computed in Python (counts, salary, skills, demand)
    facts: list[dict]              # numbered, citable facts derived from market_stats

    # --- Step 5: brief -------------------------------------------------------
    brief: dict                    # MarketBrief as a dict (the JSON output)
    brief_markdown: str            # the same brief rendered for humans

    # --- Run notes shared by all steps --------------------------------------
    notes: Annotated[list[str], operator.add]    # assumptions and decisions, shown in the brief
    errors: Annotated[list[str], operator.add]   # recoverable failures (API errors, bad LLM output)


@dataclass
class ScoutContext:
    """Per-run values that are not part of the state: who is running it (for long-term memory)."""

    user_id: str = "default"


def initial_state(request: dict[str, Any], review_plan: bool = False) -> ScoutState:
    return {"request": request, "review_plan": review_plan, "clarify_rounds": 0, "fetch_attempts": 0}
