"""End-to-end graph behaviour with a fake LLM and a fake jobs API."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from scout.runner import ScoutRunner


def test_clear_request_goes_straight_through(runner):
    r = runner.start({"role": "Data Analyst", "location": "Bangalore"})
    assert r["status"] == "done"
    b = r["brief"]
    assert b["run_notes"]["questions_and_answers"] == []
    assert b["run_notes"]["fetch_retries_used"] == 0
    # 60 fetched; every 10th is an "Intern" posting the relevance check rejects
    assert b["market_stats"]["demand"]["postings"] == 54
    assert b["hiring_outlook"]["rating"] == "Competitive"
    # Code sets confidence and evidence counts; the insight citing a fake fact id is dropped
    assert all(i["fact_ids"] and i["confidence"] in {"High", "Medium", "Low"} for i in b["insights"])
    assert any("cited no valid fact" in n for n in b["run_notes"]["assumptions"])
    assert "# Talent market brief" in r["markdown"]
    assert b["market_stats"]["market_volume"]["available"] == 60
    assert b["facts"][0]["kind"] == "market_volume"


def test_ambiguous_request_pauses_and_resumes(runner):
    r = runner.start({"role": "Engineer", "location": "Texas"})
    assert r["status"] == "waiting"
    assert r["interrupt"]["kind"] == "clarify"
    assert len(r["interrupt"]["questions"]) == 2

    r = runner.resume(r["thread_id"], {"discipline": "Software", "area": "Austin"})
    assert r["status"] == "done"
    qa = r["brief"]["run_notes"]["questions_and_answers"]
    assert [x["answer"] for x in qa] == ["Software", "Austin"]
    assert r["brief"]["role"] == "Software Engineer"


def test_vague_answers_stop_after_two_rounds(runner, fake_llm):
    fake_llm.vague_answers_stay_vague = True
    r = runner.start({"role": "Engineer", "location": "Texas"})
    r = runner.resume(r["thread_id"], "not sure")
    assert r["status"] == "waiting" and r["interrupt"]["round"] == 2
    r = runner.resume(r["thread_id"], "any")
    assert r["status"] == "done"
    assert any("still ambiguous after 2 round" in n for n in r["brief"]["run_notes"]["assumptions"])


def test_too_few_postings_broadens_at_most_twice(runner, adzuna):
    adzuna.n = 8  # well under the 30-posting threshold, on every attempt
    r = runner.start({"role": "Data Analyst", "location": "Kochi"})
    b = r["brief"]
    assert b["run_notes"]["fetch_retries_used"] == 2
    windows = sorted({c[2] for c in adzuna.calls})
    assert windows == [30, 60, 90]  # each retry actually broadened the search
    assert any("Findings are directional" in n for n in b["run_notes"]["assumptions"])


def test_broadening_stops_once_enough(runner, adzuna):
    adzuna.per_window = {30: 10, 60: 45}
    r = runner.start({"role": "Data Analyst", "location": "Pune"})
    assert r["brief"]["run_notes"]["fetch_retries_used"] == 1


def test_large_result_sets_are_batched(runner, adzuna, fake_llm):
    adzuna.n = 200
    fake_llm.pages, fake_llm.extra_variants = 4, ["Business Data Analyst"]  # 2 titles x 200 = 400 postings
    r = runner.start({"role": "Data Analyst", "location": "Bangalore"})
    assert r["status"] == "done"
    analysed = r["brief"]["run_notes"]["postings_analysed"]
    assert analysed > 200
    assert fake_llm.calls.count("BatchExtraction") == -(-analysed // 25)


def test_api_failure_does_not_crash(runner, adzuna):
    adzuna.fail = True
    r = runner.start({"role": "Data Analyst", "location": "Bangalore"})
    assert r["status"] == "done"
    b = r["brief"]
    assert b["market_stats"]["demand"]["postings"] == 0
    assert any("HTTP 503" in e for e in b["run_notes"]["errors"])
    assert b["recommendations"]["salary_band"] is None


def test_plan_review_edit(runner, adzuna):
    r = runner.start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=True)
    assert r["status"] == "waiting" and r["interrupt"]["kind"] == "review_plan"
    r = runner.resume(r["thread_id"], {"action": "edit", "plan": {"where": "Mumbai", "max_days_old": 14}})
    assert r["status"] == "done"
    assert {c[1] for c in adzuna.calls} == {"Mumbai"}
    assert any("edited the search plan" in n for n in r["brief"]["run_notes"]["assumptions"])


def test_currency_preference_is_remembered(fake_llm, adzuna):
    store = InMemoryStore()
    first = ScoutRunner(store=store).start({"role": "Data Analyst", "location": "Bangalore", "currency": "usd"}, user_id="u1")
    assert first["brief"]["recommendations"]["salary_band_converted"]["currency"] == "USD"
    # New runner (new checkpointer, new thread), same store and user: preference comes back
    second = ScoutRunner(store=store).start({"role": "Data Analyst", "location": "Bangalore"}, user_id="u1")
    assert second["brief"]["recommendations"]["salary_band_converted"]["currency"] == "USD"
    assert any("remembered currency" in n for n in second["brief"]["run_notes"]["assumptions"])


def test_brief_falls_back_to_rules_when_llm_fails(runner, fake_llm):
    fake_llm.fail_brief = True
    r = runner.start({"role": "Data Analyst", "location": "Bangalore"})
    assert r["status"] == "done"
    assert r["brief"]["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert any("rule-based fallback" in e for e in r["brief"]["run_notes"]["errors"])
