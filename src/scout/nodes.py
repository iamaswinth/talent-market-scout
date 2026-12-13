"""Graph nodes (one function per step) and the routing functions for the conditional edges.

Pattern: the LLM is used for judgement (is the request clear, what to search, is a posting
relevant, how to word the brief); plain code does every count and every routing decision.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import llm, prompts
from .analysis import build_facts, compute_market_stats, convert
from .config import COUNTRY_CURRENCY, get_settings
from .render import render_markdown
from .schemas import (
    BatchExtraction,
    BriefDraft,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    OutlookDraft,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from .state import ScoutContext, ScoutState
from .tools import dedupe, search_jobs, title_matches

MIN_SALARY_SAMPLE = 5  # fewer disclosed salaries than this => no recommended salary band
CONFIDENCE_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def _prefs_ns(runtime: Runtime[ScoutContext] | None) -> tuple[str, ...]:
    user = runtime.context.user_id if runtime and runtime.context else "default"
    return ("users", user)


def _all_variants(state: ScoutState) -> list[str]:
    """Every title variant used so far (the broadened plan may have replaced some)."""
    seen: dict[str, None] = {}
    for p in [*state.get("plan_history", []), state.get("search_plan") or {}]:
        for t in p.get("title_variants", []):
            seen.setdefault(t, None)
    return list(seen)


# =============================================================== Step 1: intake


def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Validate the request and apply long-term memory (the user's preferred currency)."""
    req = HiringRequest(**state["request"])
    notes: list[str] = []
    currency = req.currency
    store, ns = runtime.store, _prefs_ns(runtime)
    if store is not None:
        saved = store.get(ns, "preferences")
        prefs = dict(saved.value) if saved else {}
        if currency:
            if prefs.get("currency") != currency:
                store.put(ns, "preferences", {**prefs, "currency": currency})
                notes.append(f"Saved preferred currency {currency} for future runs.")
        elif prefs.get("currency"):
            currency = prefs["currency"]
            notes.append(f"Used remembered currency preference: {currency}.")
    return {"request": req.model_dump(), "currency": currency, "notes": notes}


# =============================================================== Step 2: clarify (human-in-the-loop)


def assess_request(state: ScoutState) -> dict:
    """LLM decides whether the request is specific enough. Runs again after each round of answers.

    Kept separate from the pause node on purpose: a node that calls interrupt() re-runs from the
    top when resumed, so generating the questions there would call the LLM twice (and could
    produce different questions the second time).
    """
    s = get_settings()
    rounds = state.get("clarify_rounds", 0)
    msg = f"Hiring request:\n{json.dumps(state['request'], indent=2)}"
    if qa := state.get("clarifications"):
        msg += "\n\nAnswers to clarifying questions so far:\n" + "\n".join(
            f"- Q: {x['question']}\n  A: {x['answer']}" for x in qa
        )
    if rounds >= s.max_clarify_rounds:
        msg += "\n\nThe user has already been asked twice. Do NOT ask more questions: set is_clear=true and record your assumptions."

    a = llm.structured(ClarityAssessment).invoke([SystemMessage(prompts.ASSESS_SYSTEM), HumanMessage(msg)])
    notes = [f"Assumption: {x}" for x in a.assumptions]
    a.questions = a.questions[:3]

    if not a.is_clear and (rounds >= s.max_clarify_rounds or not a.questions):
        # Guardrail: never loop forever. Proceed with the model's best interpretation, and say so.
        a.is_clear = True
        notes.append(
            f"Request still ambiguous after {rounds} round(s) of questions; proceeded with the best "
            f"interpretation: {a.resolved_role} in {a.resolved_location} ({a.country})."
        )
    return {"assessment": a.model_dump(), "notes": notes}


def route_after_assess(state: ScoutState) -> str:
    """Decision 1: is the request clear? (clear -> plan, unclear -> pause and ask)"""
    return "plan_search" if state["assessment"]["is_clear"] else "ask_clarification"


def ask_clarification(state: ScoutState) -> dict:
    """PAUSE. Show the questions, wait for answers, then add them to the state."""
    a = state["assessment"]
    round_no = state.get("clarify_rounds", 0) + 1
    answer = interrupt(
        {"kind": "clarify", "round": round_no, "ambiguities": a["ambiguities"], "questions": a["questions"]}
    )
    # Execution resumes here with the value passed in Command(resume=...).
    return {"clarify_rounds": round_no, "clarifications": _pair_answers(a["questions"], answer, round_no)}


def _pair_answers(questions: list[dict], answer, round_no: int) -> list[dict]:
    """Accept answers as {id: answer}, {question: answer}, a list, or one free-text string."""
    out = []
    if isinstance(answer, dict):
        for q in questions:
            val = answer.get(q["id"], answer.get(q["question"], ""))
            out.append({"round": round_no, "question": q["question"], "answer": str(val).strip() or "(no answer)"})
    elif isinstance(answer, list):
        for i, q in enumerate(questions):
            val = answer[i] if i < len(answer) else ""
            out.append({"round": round_no, "question": q["question"], "answer": str(val).strip() or "(no answer)"})
    else:
        text = str(answer or "").strip() or "(no answer)"
        out.append({"round": round_no, "question": " / ".join(q["question"] for q in questions), "answer": text})
    return out


# =============================================================== Step 3: plan, (review), fetch, broaden


def plan_search(state: ScoutState) -> dict:
    a, req = state["assessment"], state["request"]
    msg = (
        f"Role: {a['resolved_role']}\nLocation: {a['resolved_location']}\nCountry: {a['country']}\n"
        f"Seniority: {req.get('seniority') or 'not specified'}\nWork mode: {req.get('work_mode') or 'not specified'}\n"
        f"Extra notes: {req.get('notes') or 'none'}"
    )
    plan = llm.structured(SearchPlan).invoke([SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(msg)])
    plan.country = a["country"]  # the assessment owns the country decision
    return {"search_plan": plan.model_dump(), "plan_history": [{"stage": "initial", **plan.model_dump()}]}


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan") else "fetch_postings"


def review_plan(state: ScoutState) -> dict:
    """Optional second PAUSE: the user approves or edits the search plan before we spend API calls."""
    plan = state["search_plan"]
    decision = interrupt({"kind": "review_plan", "plan": plan})
    if isinstance(decision, dict) and decision.get("action") == "edit":
        try:
            edited = SearchPlan(**{**plan, **(decision.get("plan") or {})})
        except ValidationError as e:
            return {"errors": [f"Edited plan was invalid ({e.error_count()} errors); kept the original plan."]}
        return {
            "search_plan": edited.model_dump(),
            "plan_history": [{"stage": "edited by user", **edited.model_dump()}],
            "notes": [f"User edited the search plan: titles {edited.title_variants}, {edited.where}, last {edited.max_days_old} days."],
        }
    return {"notes": ["User approved the search plan."]}


def fetch_postings(state: ScoutState) -> dict:
    """Tool calling: the model decides which search_jobs calls to make for the plan; code runs them."""
    s = get_settings()
    plan = SearchPlan(**state["search_plan"])
    attempt = state.get("fetch_attempts", 0) + 1
    existing = state.get("postings") or []
    notes: list[str] = []
    errors: list[str] = []

    calls: list[dict] = []
    try:
        ai = llm.with_tools([search_jobs]).invoke(
            [
                SystemMessage(prompts.FETCH_SYSTEM),
                HumanMessage(f"Search plan:\n{plan.model_dump_json(indent=2)}\n\nAttempt {attempt}. Postings already collected: {len(existing)}."),
            ]
        )
        calls = [c for c in ai.tool_calls if c["name"] == "search_jobs"]
    except Exception as e:  # model down or malformed tool call: fall back to the plan itself
        errors.append(f"Model could not plan tool calls ({type(e).__name__}); ran the plan's searches directly.")
    if not calls:
        calls = [
            {"name": "search_jobs", "id": f"plan-{attempt}-{i}", "type": "tool_call",
             "args": {"title": t, "location": plan.where, "country": plan.country, "max_days_old": plan.max_days_old, "pages": 2}}
            for i, t in enumerate(plan.title_variants)
        ]
        if not errors:
            notes.append("Model made no tool calls; ran the plan's searches directly.")

    # Guardrails: cap the number of calls, and keep every call in the plan's country.
    calls = [{**c, "type": "tool_call", "args": {**c["args"], "country": plan.country}} for c in calls[: s.max_tool_calls_per_fetch]]
    results = search_jobs.batch(calls, config={"max_concurrency": 3})

    fetched: list[dict] = []
    log: list[dict] = []
    for call, msg in zip(calls, results):
        art = msg.artifact or {}
        got = art.get("postings", [])
        fetched.extend(got)
        log.append({"attempt": attempt, "args": call["args"], "returned": len(got),
                    "total_available": art.get("total_available"), "result": msg.content})
        if msg.content.startswith(("ERROR", "PARTIAL")):
            errors.append(f"search_jobs({call['args'].get('title')!r}): {msg.content}")

    merged = dedupe(existing + fetched)
    variants = _all_variants(state)
    matched = sum(title_matches(p["title"], variants) for p in merged)
    return {
        "postings": merged,
        "postings_fetched_raw": state.get("postings_fetched_raw", 0) + len(fetched),
        "matched_count": matched,
        "fetch_attempts": attempt,
        "search_log": log,
        "notes": notes,
        "errors": errors,
    }


def route_after_fetch(state: ScoutState) -> str:
    """Decision 2: enough postings? (enough -> analyse, too few -> broaden, at most twice)"""
    s = get_settings()
    if state.get("matched_count", 0) >= s.min_postings:
        return "prepare_analysis"
    if state.get("fetch_attempts", 1) - 1 < s.max_fetch_retries:
        return "broaden_search"
    return "prepare_analysis"  # retries used up: continue with what we have (and say so)


def broaden_search(state: ScoutState) -> dict:
    s = get_settings()
    old = SearchPlan(**state["search_plan"])
    retry_no = state.get("fetch_attempts", 1)
    per_title = {}
    for entry in state.get("search_log", []):
        if entry["attempt"] == retry_no:
            per_title[entry["args"].get("title")] = entry["returned"]
    msg = (
        f"Current plan:\n{old.model_dump_json(indent=2)}\n\n"
        f"Relevant postings found so far: {state.get('matched_count', 0)} (need {s.min_postings}).\n"
        f"Postings returned per title in the last attempt: {json.dumps(per_title)}"
    )
    new: SearchPlan | None
    try:
        new = llm.structured(SearchPlan).invoke([SystemMessage(prompts.BROADEN_SYSTEM), HumanMessage(msg)])
        new.country = old.country
    except Exception:
        new = None
    if new is None or not _is_broader(old, new):
        # Deterministic fallback so a retry is never a repeat of the same search.
        new = old.model_copy(update={"max_days_old": min(90, max(old.max_days_old * 2, 60)), "rationale": "Widened the date range."})
    return {
        "search_plan": new.model_dump(),
        "plan_history": [{"stage": f"broadened (retry {retry_no})", **new.model_dump()}],
        "notes": [f"Retry {retry_no}: only {state.get('matched_count', 0)} relevant postings (< {s.min_postings}); broadened the search. {new.rationale}"],
    }


def _is_broader(old: SearchPlan, new: SearchPlan) -> bool:
    return bool(set(new.title_variants) - set(old.title_variants)) or new.max_days_old > old.max_days_old or new.where != old.where


# =============================================================== Step 4: analyse (batched, parallel)


def prepare_analysis(state: ScoutState) -> dict:
    s = get_settings()
    postings = state.get("postings") or []
    variants = _all_variants(state)
    pool = [p for p in postings if title_matches(p["title"], variants)]
    notes: list[str] = []
    if not pool and postings:
        pool = postings
        notes.append(f"No posting titles matched the plan exactly; sent all {len(postings)} fetched postings to the relevance check.")
    if len(pool) > s.max_postings_analysed:
        notes.append(f"{len(pool)} matching postings; analysed the newest {s.max_postings_analysed} to bound cost.")
        pool = pool[: s.max_postings_analysed]
    if len(pool) < s.min_postings:
        notes.append(
            f"Only {len(pool)} matching postings after {state.get('fetch_attempts', 1) - 1} broadened search(es). "
            "Findings are directional; see the confidence tags."
        )
    return {"analysis_postings": pool, "notes": notes}


def fan_out_batches(state: ScoutState):
    """Send API: one analyse_batch task per batch, run in parallel. Results merge via the reducer."""
    pool = state.get("analysis_postings") or []
    if not pool:
        return "merge_analysis"
    s = get_settings()
    req, a = state["request"], state["assessment"]
    slim = [{"id": p["id"], "title": p["title"], "company": p.get("company"), "description": (p.get("description") or "")[:700]} for p in pool]
    return [
        Send("analyse_batch", {
            "batch_id": i // s.batch_size,
            "postings": slim[i : i + s.batch_size],
            "role": a["resolved_role"],
            "location": a["resolved_location"],
            "seniority": req.get("seniority"),
        })
        for i in range(0, len(slim), s.batch_size)
    ]


def analyse_batch(payload: dict) -> dict:
    """Runs once per batch, in parallel. Receives only its batch (the Send payload), not the full state."""
    ids = [p["id"] for p in payload["postings"]]
    system = prompts.EXTRACT_SYSTEM.format(
        role=payload["role"], location=payload["location"],
        seniority=f" (seniority: {payload['seniority']})" if payload.get("seniority") else "",
    )
    text = "\n\n".join(
        f"posting_id: {p['id']}\ntitle: {p['title']}\ncompany: {p['company'] or 'unknown'}\ntext: {p['description']}"
        for p in payload["postings"]
    )
    try:
        res = llm.structured(BatchExtraction).invoke([SystemMessage(system), HumanMessage(text)])
        by_id = {e.posting_id: e for e in res.postings if e.posting_id in ids}
        result = {
            "batch_id": payload["batch_id"],
            "extractions": [{"id": k, "is_relevant": e.is_relevant, "skills": e.skills} for k, e in by_id.items()],
            "missing": [i for i in ids if i not in by_id],
            "error": None,
        }
    except Exception as e:  # after retries + fallback model: keep going without this batch's skills
        result = {"batch_id": payload["batch_id"], "extractions": [], "missing": ids, "error": f"{type(e).__name__}: {str(e)[:160]}"}
    return {"batch_results": [result]}


def merge_analysis(state: ScoutState) -> dict:
    s = get_settings()
    pool = state.get("analysis_postings") or []
    relevant_ids: set[str] = set()
    unverified: set[str] = set()
    skills_by_id: dict[str, list[str]] = {}
    errors: list[str] = []
    for r in state.get("batch_results", []):
        for e in r["extractions"]:
            if e["is_relevant"]:
                relevant_ids.add(e["id"])
                skills_by_id[e["id"]] = e["skills"]
        unverified.update(r["missing"])
        if r["error"]:
            errors.append(f"Analysis batch {r['batch_id']} failed: {r['error']}")

    # Postings the LLM didn't return a verdict for still passed the title filter: keep them for
    # volume and pay, but leave them out of the skills base (we don't know their skills).
    relevant = [p for p in pool if p["id"] in relevant_ids or p["id"] in unverified]
    plan = state["search_plan"]
    stats = compute_market_stats(relevant, skills_by_id, COUNTRY_CURRENCY[plan["country"]], s.fx_per_usd, plan.get("max_days_old"))
    # How big the market is according to Adzuna, which can be far more than the sample we fetched.
    # Titles overlap, so we report the largest single-title count as a floor, not a sum.
    biggest = max((e for e in state.get("search_log", []) if e.get("total_available")),
                  key=lambda e: e["total_available"], default=None)
    if biggest:
        stats["market_volume"] = {"title": biggest["args"].get("title"), "available": biggest["total_available"],
                                  "window_days": biggest["args"].get("max_days_old")}
    stats["relevance"] = {"analysed": len(pool), "relevant": len(relevant), "judged_irrelevant": len(pool) - len(relevant), "unverified": len(unverified)}

    notes = []
    if pool and len(pool) - len(relevant):
        notes.append(f"The relevance check removed {len(pool) - len(relevant)} of {len(pool)} postings as not matching the role.")
    if unverified:
        notes.append(f"{len(unverified)} postings got no relevance verdict from the model; counted for volume and pay, not skills.")
    if (mv := stats.get("market_volume")) and mv["available"] > len(pool):
        notes.append(f"Adzuna lists {mv['available']} postings for '{mv['title']}'; this run analysed a sample of "
                     f"{len(pool)} (the newest), to stay within the API budget.")
    return {"market_stats": stats, "facts": build_facts(stats), "notes": notes, "errors": errors}


# =============================================================== Step 5: brief


def write_brief(state: ScoutState) -> dict:
    s = get_settings()
    facts, stats = state.get("facts") or [], state["market_stats"]
    a, req, plan = state["assessment"], state["request"], state["search_plan"]
    by_id = {f["id"]: f for f in facts}
    notes: list[str] = []
    errors: list[str] = []

    fact_lines = "\n".join(f"{f['id']} [{f['confidence']}, n={f['postings_count']}]: {f['statement']}" for f in facts)
    msg = (
        f"Role: {a['resolved_role']}\nLocation: {a['resolved_location']} ({a['country']})\n"
        f"Seniority: {req.get('seniority') or 'not specified'}\n\nFACTS:\n{fact_lines}"
    )
    try:
        draft = llm.structured(BriefDraft).invoke([SystemMessage(prompts.BRIEF_SYSTEM), HumanMessage(msg)])
    except Exception as e:
        errors.append(f"Brief writer failed ({type(e).__name__}); used the rule-based fallback brief.")
        draft = _fallback_draft(facts, stats, a)

    # Code, not the model, decides each insight's confidence and evidence count.
    insights: list[Insight] = []
    for ins in draft.insights:
        ids = [i for i in ins.fact_ids if i in by_id]
        if not ids:
            notes.append(f"Dropped an insight that cited no valid fact: {ins.statement[:80]!r}")
            continue
        conf = min((by_id[i]["confidence"] for i in ids), key=CONFIDENCE_ORDER.get)
        statement = _FACT_REF.sub("", ins.statement).strip()  # the Facts column already shows the ids
        insights.append(Insight(statement=statement, confidence=conf, postings_count=min(by_id[i]["postings_count"] for i in ids), fact_ids=ids))
        if bad := _unverified_numbers(statement, [by_id[i]["statement"] for i in ids]):
            notes.append(f"Check: insight mentions {', '.join(bad)} which is not in its cited facts: {ins.statement[:80]!r}")

    sal = stats["salary"]
    band = converted = None
    if sal["disclosed"] >= MIN_SALARY_SAMPLE:
        band = SalaryBand(currency=sal["currency"], low=sal["p25"], high=sal["p75"],
                          basis=f"Middle 50% of {sal['disclosed']} disclosed salaries (annualised)")
        pref = state.get("currency")
        if pref and pref != sal["currency"]:
            lo, hi = convert(sal["p25"], sal["currency"], pref, s.fx_per_usd), convert(sal["p75"], sal["currency"], pref, s.fx_per_usd)
            if lo and hi:
                converted = SalaryBand(currency=pref, low=round(lo, -2), high=round(hi, -2),
                                       basis=f"Approximate conversion from {sal['currency']} at a fixed reference rate (not live FX)")
    else:
        notes.append(f"Only {sal['disclosed']} postings disclosed pay (need {MIN_SALARY_SAMPLE}); no salary band recommended.")

    brief = MarketBrief(
        role=a["resolved_role"],
        location=a["resolved_location"],
        country=a["country"],
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=_first_sentences(draft.summary, 3),
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.recommended_title,
            salary_band=band,
            salary_band_converted=converted,
            top_skills=[x["skill"] for x in stats["skills"]["top_skills"] if x["postings"] >= 2][:6]
            or [x["skill"] for x in stats["skills"]["top_skills"][:3]],
        ),
        hiring_outlook=HiringOutlook(rating=draft.outlook.rating, reason=draft.outlook.reason),
        market_stats=stats,
        facts=facts,
        run_notes=RunNotes(
            questions_and_answers=state.get("clarifications", []),
            searches=[{k: v for k, v in e.items() if k != "result"} for e in state.get("search_log", [])],
            postings_fetched=state.get("postings_fetched_raw", 0),
            postings_after_dedupe=len(state.get("postings") or []),
            postings_analysed=len(state.get("analysis_postings") or []),
            postings_relevant=stats["demand"]["postings"],
            fetch_retries_used=max(0, state.get("fetch_attempts", 1) - 1),
            assumptions=[*state.get("notes", []), *notes],
            errors=[*state.get("errors", []), *errors],
        ),
    )
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief), "notes": notes, "errors": errors}


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹$£€0-9])")


def _first_sentences(text: str, n: int) -> str:
    """Guardrail for the spec's 2-3 sentence summary: keep at most n sentences."""
    return " ".join(_SENTENCE_END.split(text.strip())[:n])


_FACT_REF = re.compile(r"\s*\((?:facts?\s*)?F\d+(?:\s*(?:,|and)\s*F\d+)*\)", re.I)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def _unverified_numbers(text: str, fact_texts: list[str]) -> list[str]:
    """Numbers in an insight that don't appear in any fact it cites (a cheap hallucination check)."""
    pool = " ".join(fact_texts)
    found = (n.rstrip(",%") for n in _NUM.findall(text))  # "169,650," at a clause end is still 169,650
    return [n for n in found if len(n) > 1 and n not in pool]


def _fallback_draft(facts: list[dict], stats: dict, a: dict) -> BriefDraft:
    """Rule-based brief used only if the LLM fails entirely, so the run still ends with a brief."""
    d = stats["demand"]
    n = d["postings"]
    if n < 10:
        rating, reason = "Hard to fill", f"Only {n} relevant postings: a niche profile, expect a small talent pool."
    elif d["posted_last_7_days"] / n >= 0.4 and d["distinct_employers"] >= 20:
        rating, reason = "Competitive", f"{d['distinct_employers']} employers hiring, {d['posted_last_7_days']} postings in the last 7 days."
    else:
        rating, reason = "Favourable", f"{n} postings from {d['distinct_employers']} employers, without a recent surge."
    usable = facts[:5] or [{"id": "F1", "statement": "No relevant postings found"}]
    return BriefDraft(
        summary=f"{n} relevant postings for {a['resolved_role']} in {a['resolved_location']}. This brief was generated by rules because the language model was unavailable.",
        insights=[InsightDraft(statement=f["statement"], fact_ids=[f["id"]]) for f in usable],
        recommended_title=(d["top_titles"][0]["title"].title() if d["top_titles"] else a["resolved_role"]),
        outlook=OutlookDraft(rating=rating, reason=reason),
    )
