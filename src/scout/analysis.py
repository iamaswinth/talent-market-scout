"""Market statistics, computed in plain Python from the postings.

Design rule: the LLM judges (is this posting relevant? which skills does it mention?) and
this module counts. Every number in the brief comes from here, so it can be traced back to
specific postings and re-computed.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .skills import canonical_skill
from .tools import _norm, age_days

# ---------------------------------------------------------------- confidence thresholds
# An insight's confidence depends on how many postings stand behind it.
HIGH_MIN_POSTINGS = 30     # >= 30: a share like "40% ask for SQL" is stable to within ~±10 points
MEDIUM_MIN_POSTINGS = 10   # 10-29: directionally useful, share with a caveat
#                            <10: Low, directional only
LOW_DISCLOSURE_SHARE = 0.25  # if fewer than 25% of postings show pay, salary facts are capped at Medium:
#                              the employers who publish pay may not be representative.


MIN_SKILL_MENTIONS = 3       # a skill named in only 1-2 postings could be one employer's quirk: Low
HIGH_SKILL_MENTIONS = 10     # "High" for a skill needs it named in 10+ postings, not just a large base


def confidence_for(n: int, *, kind: str = "count", disclosure_share: float | None = None, mentions: int | None = None) -> str:
    level = "High" if n >= HIGH_MIN_POSTINGS else "Medium" if n >= MEDIUM_MIN_POSTINGS else "Low"
    if kind == "salary" and level == "High" and (disclosure_share or 0) < LOW_DISCLOSURE_SHARE:
        level = "Medium"
    if kind == "skill" and mentions is not None:
        if mentions < MIN_SKILL_MENTIONS:
            level = "Low"
        elif mentions < HIGH_SKILL_MENTIONS and level == "High":
            level = "Medium"
    return level


# ---------------------------------------------------------------- salary normalisation
# Adzuna mostly reports annual pay, but hourly and monthly figures slip through (US hourly
# contracts, Indian monthly stipends). We infer the period from the size of the number.
# (hourly if below, monthly if below, plausible annual min, plausible annual max)
PERIOD_RULES: dict[str, tuple[float, float, float, float]] = {
    "USD": (200, 15_000, 10_000, 1_500_000),
    "GBP": (150, 12_000, 8_000, 1_200_000),
    "EUR": (150, 12_000, 8_000, 1_200_000),
    "INR": (1_500, 100_000, 60_000, 30_000_000),
}
HOURS_PER_YEAR = 2080  # 40 hours x 52 weeks


def _rules(currency: str, fx_per_usd: dict[str, float]) -> tuple[float, float, float, float]:
    if currency in PERIOD_RULES:
        return PERIOD_RULES[currency]
    r = fx_per_usd.get(currency, 1.0)
    h, m, lo, hi = PERIOD_RULES["USD"]
    return (h * r, m * r, lo * r, hi * r)


def annualise(value: float, currency: str, fx_per_usd: dict[str, float]) -> tuple[float, str]:
    hourly_below, monthly_below, _, _ = _rules(currency, fx_per_usd)
    if value < hourly_below:
        return value * HOURS_PER_YEAR, "hourly"
    if value < monthly_below:
        return value * 12, "monthly"
    return value, "annual"


def salary_stats(postings: list[dict], currency: str, fx_per_usd: dict[str, float]) -> dict:
    """Median and middle 50% of disclosed (not predicted) annualised pay."""
    n = len(postings)
    _, _, plaus_lo, plaus_hi = _rules(currency, fx_per_usd)
    values: list[float] = []
    periods: Counter = Counter()
    predicted = missing = outliers = 0
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        if lo is None and hi is None:
            missing += 1
            continue
        if p.get("salary_is_predicted"):
            predicted += 1
            continue
        point = (lo + hi) / 2 if lo and hi else (lo or hi)
        annual, period = annualise(point, currency, fx_per_usd)
        if not plaus_lo <= annual <= plaus_hi:
            outliers += 1
            continue
        values.append(annual)
        periods[period] += 1

    out = {
        "currency": currency,
        "period": "annual",
        "postings": n,
        "disclosed": len(values),
        "disclosure_share": round(len(values) / n, 3) if n else 0.0,
        "excluded_predicted": predicted,
        "missing": missing,
        "excluded_outliers": outliers,
        "periods_detected": dict(periods),
        "median": None, "p25": None, "p75": None, "min": None, "max": None,
    }
    if values:
        values.sort()
        q = statistics.quantiles(values, n=4, method="inclusive") if len(values) >= 2 else [values[0]] * 3
        out.update(median=round(q[1]), p25=round(q[0]), p75=round(q[2]), min=round(values[0]), max=round(values[-1]))
    return out


# ---------------------------------------------------------------- demand


_COMPANY_SUFFIX = re.compile(
    r"[\s,]+(inc|incorporated|corp|corporation|co|company|llc|llp|ltd|limited|plc|pvt|private|gmbh|group|technologies)\.?$",
    re.I,
)


def company_name(name: str) -> str:
    """'Oracle Corporation' and 'Oracle' are the same employer; 'Acme Pvt Ltd' -> 'Acme'."""
    prev = None
    name = name.strip()
    while prev != name:
        prev, name = name, _COMPANY_SUFFIX.sub("", name).strip()
    return name or prev


def demand_stats(postings: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = [a for p in postings if (a := age_days(p.get("created"), now)) is not None]
    employers = Counter(company_name(p["company"]) for p in postings if p.get("company"))
    locations = Counter(p["location"] for p in postings if p.get("location"))
    # Group titles case-insensitively, but show the spelling employers use most.
    titles = Counter(_norm(p.get("title")) for p in postings if p.get("title"))
    spellings: dict[str, Counter] = {}
    for p in postings:
        if p.get("title"):
            spellings.setdefault(_norm(p["title"]), Counter())[p["title"].strip()] += 1
    contract = Counter(p.get("contract_time") or "unspecified" for p in postings)
    return {
        "postings": len(postings),
        "distinct_employers": len(employers),
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "top_employers": [{"name": k, "postings": v} for k, v in employers.most_common(8)],
        "top_locations": [{"name": k, "postings": v} for k, v in locations.most_common(5)],
        "top_titles": [{"title": spellings[k].most_common(1)[0][0], "postings": v} for k, v in titles.most_common(8)],
        "contract_time": dict(contract),
    }


# ---------------------------------------------------------------- skills


def skill_stats(extractions: dict[str, list[str]], top: int = 15) -> dict:
    """Count each canonical skill once per posting (a posting saying 'SQL' three times counts once).

    Shares are measured against postings whose text names at least one skill. Adzuna returns only
    the first 500 characters of a posting, which is often just the company introduction; counting
    those as "doesn't need SQL" would understate every skill.
    """
    counter: Counter = Counter()
    listing = 0
    for skills in extractions.values():
        found = {c for s in skills if (c := canonical_skill(s))}
        listing += bool(found)
        counter.update(found)
    base = listing
    return {
        "postings_with_extraction": len(extractions),
        "postings_listing_skills": listing,
        "top_skills": [
            {"skill": k, "postings": v, "share": round(v / base, 3) if base else 0.0}
            for k, v in counter.most_common(top)
        ],
    }


# ---------------------------------------------------------------- facts


def _money(v: float | None, cur: str) -> str:
    if v is None:
        return "n/a"
    if cur == "INR":
        return f"₹{v / 100_000:.1f} lakh"
    sym = {"USD": "$", "GBP": "£", "EUR": "€"}.get(cur, cur + " ")
    return f"{sym}{v:,.0f}"


def build_facts(stats: dict) -> list[dict]:
    """Turn the stats into numbered, citable facts. Each fact carries the postings behind it."""
    facts: list[dict] = []

    def add(kind: str, statement: str, n: int, **extra) -> None:
        facts.append({"id": f"F{len(facts) + 1}", "kind": kind, "statement": statement, "postings_count": n, **extra})

    d, sal, sk = stats["demand"], stats["salary"], stats["skills"]
    n = d["postings"]
    window = stats.get("max_days_old")
    if mv := stats.get("market_volume"):
        # A direct count from the jobs API, so it is as reliable as the API itself.
        add("market_volume", f"Adzuna lists {mv['available']} postings titled '{mv['title']}' in the last "
            f"{mv['window_days']} days (all employers, before our relevance check)", mv["available"])
    add("volume", f"{n} relevant postings analysed" + (f" from the last {window} days" if window else ""), n)
    if n:
        add("recency", f"{d['posted_last_7_days']} of {n} postings ({d['posted_last_7_days'] / n:.0%}) were posted in the last 7 days", n)
        add("employers", f"{d['distinct_employers']} distinct employers are hiring", n)
        if d["top_employers"]:
            tops = ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"][:5])
            top_share = sum(e["postings"] for e in d["top_employers"][:5]) / n
            add("employers", f"Top hiring employers: {tops}; the top 5 account for {top_share:.0%} of postings", n)
        if d["top_titles"]:
            add("titles", "Most common titles: " + ", ".join(f"'{t['title']}' ({t['postings']})" for t in d["top_titles"][:4]), n)
        part_time = d["contract_time"].get("part_time", 0)
        if part_time:
            add("contract", f"{part_time} of {n} postings are part-time", n)

    cur = sal["currency"]
    if n:
        add(
            "salary_disclosure",
            f"{sal['disclosed']} of {n} postings ({sal['disclosure_share']:.0%}) disclose pay "
            f"({sal['excluded_predicted']} had only an Adzuna-estimated salary and were excluded)",
            n,
        )
    if sal["median"] is not None:
        add(
            "salary",
            f"Disclosed pay: median {_money(sal['median'], cur)} per year, middle 50% "
            f"{_money(sal['p25'], cur)}–{_money(sal['p75'], cur)} ({cur}, annualised)",
            sal["disclosed"],
            disclosure_share=sal["disclosure_share"],
        )
    base, total = sk["postings_listing_skills"], sk["postings_with_extraction"]
    if total:
        add("skill_coverage", f"{base} of {total} posting snippets name at least one specific skill "
            "(Adzuna returns only the first 500 characters of each posting)", total)
    for s in [x for x in sk["top_skills"] if x["postings"] >= 2][:8]:
        add("skill", f"{s['skill']} is named in {s['postings']} of {base} postings that list skills ({s['share']:.0%})",
            base, mentions=s["postings"])

    for f in facts:
        f["confidence"] = confidence_for(f["postings_count"], kind=f["kind"],
                                         disclosure_share=f.get("disclosure_share"), mentions=f.get("mentions"))
    return facts


def compute_market_stats(
    postings: list[dict],
    extractions: dict[str, list[str]],
    currency: str,
    fx_per_usd: dict[str, float],
    max_days_old: int | None = None,
) -> dict:
    return {
        "demand": demand_stats(postings),
        "salary": salary_stats(postings, currency, fx_per_usd),
        "skills": skill_stats(extractions),
        "max_days_old": max_days_old,
    }


def convert(value: float, src: str, dst: str, fx_per_usd: dict[str, float]) -> float | None:
    if src == dst:
        return value
    if src not in fx_per_usd or dst not in fx_per_usd:
        return None
    return value / fx_per_usd[src] * fx_per_usd[dst]
