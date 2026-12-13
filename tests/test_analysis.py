"""Unit tests for the numbers: these are what the brief's credibility rests on."""

from scout.analysis import company_name, annualise, build_facts, compute_market_stats, confidence_for, salary_stats, skill_stats
from scout.config import DEFAULT_FX_PER_USD as FX
from scout.skills import canonical_skill
from scout.tools import dedupe, title_matches


def p(i, lo=None, hi=None, predicted=False, **kw):
    return {"id": str(i), "title": "Data Analyst", "company": f"C{i}", "location": "X", "created": None,
            "salary_min": lo, "salary_max": hi, "salary_is_predicted": predicted, **kw}


def test_annualise_detects_period():
    assert annualise(25, "USD", FX) == (25 * 2080, "hourly")
    assert annualise(6000, "USD", FX) == (72000, "monthly")
    assert annualise(95000, "USD", FX) == (95000, "annual")
    assert annualise(40000, "INR", FX) == (480000, "monthly")
    assert annualise(900000, "INR", FX) == (900000, "annual")


def test_salary_stats_excludes_predicted_and_uses_midpoints():
    ps = [p(1, 80000, 100000), p(2, 100000, 120000), p(3, 120000, 140000), p(4, 50, 60),  # hourly 55 -> 114,400
          p(5, 90000, 90000, predicted=True), p(6)]
    s = salary_stats(ps, "USD", FX)
    assert s["disclosed"] == 4 and s["excluded_predicted"] == 1 and s["missing"] == 1
    assert s["disclosure_share"] == round(4 / 6, 3)
    assert s["median"] == round((110000 + 114400) / 2)
    assert s["periods_detected"] == {"annual": 3, "hourly": 1}


def test_salary_outliers_dropped():
    s = salary_stats([p(1, 5_000_000, 6_000_000), p(2, 90000, 110000)], "USD", FX)
    assert s["excluded_outliers"] == 1 and s["median"] == 100000


def test_skills_counted_once_per_posting_and_variants_merged():
    s = skill_stats({"a": ["Postgres", "PostgreSQL", "SQL"], "b": ["postgresql", "MS Excel"], "c": []})
    top = {x["skill"]: x["postings"] for x in s["top_skills"]}
    assert top["PostgreSQL"] == 2 and top["SQL"] == 1 and top["Excel"] == 1
    assert s["postings_with_extraction"] == 3 and s["postings_listing_skills"] == 2
    assert {x["skill"]: x["share"] for x in s["top_skills"]}["PostgreSQL"] == 1.0


def test_canonical_skill_cleanup():
    assert canonical_skill("Python skills") == "Python"
    assert canonical_skill("  power bi ") == "Power BI"
    assert canonical_skill("data modelling") == "Data modelling"
    assert canonical_skill("   ") is None


def test_confidence_thresholds():
    assert confidence_for(30) == "High"
    assert confidence_for(29) == "Medium"
    assert confidence_for(9) == "Low"
    assert confidence_for(50, kind="salary", disclosure_share=0.1) == "Medium"
    assert confidence_for(50, kind="skill", mentions=2) == "Low"
    assert confidence_for(50, kind="skill", mentions=4) == "Medium"
    assert confidence_for(50, kind="skill", mentions=12) == "High"


def test_company_names_merge_legal_suffixes():
    assert company_name("Oracle Corporation") == "Oracle"
    assert company_name("Acme Technologies Pvt. Ltd.") == "Acme"
    assert company_name("Inc") == "Inc"


def test_dedupe_ids_and_reposts():
    ps = [p(1), p(1), {**p(2), "company": "C1"}, p(3)]
    out = dedupe(ps)
    assert [x["id"] for x in out] == ["1", "3"]


def test_title_matching_ignores_seniority_and_plurals():
    assert title_matches("Senior Data Analyst - SQL", ["Data Analyst"])
    assert title_matches("Data Analysts (Remote)", ["Data Analyst"])
    assert not title_matches("Data Engineer", ["Data Analyst"])


def test_facts_have_ids_counts_and_confidence():
    ps = [p(i, 80000 + i * 1000, 90000 + i * 1000) for i in range(40)]
    stats = compute_market_stats(ps, {str(i): ["SQL"] for i in range(40)}, "USD", FX, 30)
    facts = build_facts(stats)
    assert facts[0]["statement"].startswith("40 relevant postings analysed")
    assert all({"id", "postings_count", "confidence"} <= f.keys() for f in facts)
    assert any(f["kind"] == "skill" and "40 of 40" in f["statement"] for f in facts)


def test_number_check_and_summary_guardrail():
    from scout.nodes import _first_sentences, _unverified_numbers
    assert _unverified_numbers("middle 50% from $129,025 to $169,650, which is high", ["$129,025–$169,650 middle 50%"]) == []
    assert _unverified_numbers("median $150,000", ["median $148,750"]) == ["150,000"]
    assert _first_sentences("One is ₹16.0 lakh. Two. Three! Four.", 3) == "One is ₹16.0 lakh. Two. Three!"
