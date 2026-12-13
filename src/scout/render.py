"""Render a MarketBrief as readable Markdown (the JSON is the same object, dumped)."""

from __future__ import annotations

from .analysis import _money
from .schemas import MarketBrief

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def _band(b) -> str:
    return f"{_money(b.low, b.currency)} – {_money(b.high, b.currency)} per year ({b.currency}). {b.basis}."


def render_markdown(b: MarketBrief) -> str:
    st = b.market_stats
    d, sal, sk = st["demand"], st["salary"], st["skills"]
    rn = b.run_notes
    L: list[str] = [f"# Talent market brief: {b.role}, {b.location} ({b.country.upper()})", ""]
    L += [f"_Generated {b.generated_at} from {rn.postings_relevant} relevant job postings (Adzuna)._", ""]
    L += ["## Summary", "", b.summary, ""]

    L += ["## Hiring outlook", "", f"**{OUTLOOK[b.hiring_outlook.rating]}**: {b.hiring_outlook.reason}", ""]

    L += ["## Insights", "", "| Insight | Confidence | Postings | Facts |", "|---|---|---|---|"]
    for i in b.insights:
        L.append(f"| {i.statement} | {BADGE[i.confidence]} | {i.postings_count} | {', '.join(i.fact_ids)} |")
    L += ["", "Confidence: **High** = 30+ postings behind the finding; **Medium** = 10–29 (or salary data "
          "where under 25% of postings disclose pay); **Low** = under 10, or a skill named in fewer than 3 postings. "
          "Directional only.", ""]

    r = b.recommendations
    L += ["## Recommendations", "", f"- **Job title:** {r.job_title}"]
    L.append(f"- **Salary band:** {_band(r.salary_band)}" if r.salary_band else "- **Salary band:** not enough disclosed salaries to recommend one.")
    if r.salary_band_converted:
        L.append(f"- **In {r.salary_band_converted.currency}:** {_band(r.salary_band_converted)}")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) if r.top_skills else 'no skills were extracted'}")
    L.append("")

    L += ["## Market data", "", "**Demand**", ""]
    if mv := st.get("market_volume"):
        L.append(f"- Adzuna lists **{mv['available']}** postings titled “{mv['title']}” in the last {mv['window_days']} days; "
                 f"this brief analyses a sample of {rn.postings_analysed}.")
    L.append(f"- {d['postings']} relevant postings from {d['distinct_employers']} employers; "
             f"{d['posted_last_7_days']} posted in the last 7 days, {d['posted_last_30_days']} in the last 30.")
    if d["top_employers"]:
        L.append("- Top employers: " + ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"][:6]))
    L += ["", "**Pay** (disclosed salaries only, annualised)", ""]
    if sal["median"] is not None:
        cur = sal["currency"]
        L.append(f"- Median {_money(sal['median'], cur)}; middle 50% {_money(sal['p25'], cur)} – {_money(sal['p75'], cur)}; "
                 f"range {_money(sal['min'], cur)} – {_money(sal['max'], cur)}.")
    L.append(f"- {sal['disclosed']} of {sal['postings']} postings disclose pay ({sal['disclosure_share']:.0%}). "
             f"Excluded: {sal['excluded_predicted']} Adzuna-estimated, {sal['excluded_outliers']} implausible; {sal['missing']} had no salary.")
    if sal["periods_detected"]:
        L.append(f"- Pay periods detected and converted to annual: {sal['periods_detected']}.")
    L += ["", f"**Skills** (counted once per posting; shares are out of the {sk['postings_listing_skills']} of "
          f"{sk['postings_with_extraction']} postings whose snippet names any skill)", ""]
    if sk["top_skills"]:
        L += ["| Skill | Postings | Share |", "|---|---|---|"]
        L += [f"| {s['skill']} | {s['postings']} | {s['share']:.0%} |" for s in sk["top_skills"][:12]]
    else:
        L.append("- No skills extracted.")
    L.append("")

    L += ["## Run notes", ""]
    if rn.questions_and_answers:
        L += ["**Questions asked**", ""]
        L += [f"- (round {q['round']}) {q['question']} → _{q['answer']}_" for q in rn.questions_and_answers]
        L.append("")
    else:
        L += ["- The request was clear; no questions were asked.", ""]
    L.append(f"- Postings: {rn.postings_fetched} fetched → {rn.postings_after_dedupe} after de-duplication → "
             f"{rn.postings_analysed} analysed → {rn.postings_relevant} relevant.")
    L.append(f"- Search retries used: {rn.fetch_retries_used} of 2.")
    L += ["", "**Searches run**", ""]
    L += [f"- Attempt {s['attempt']}: “{s['args'].get('title')}” in {s['args'].get('location') or 'whole country'} "
          f"({s['args'].get('country')}, last {s['args'].get('max_days_old')} days) → {s['returned']} fetched"
          + (f" of {s['total_available']} available" if s.get("total_available") else "") for s in rn.searches]
    if rn.assumptions:
        L += ["", "**Assumptions and decisions**", ""] + [f"- {x}" for x in rn.assumptions]
    if rn.errors:
        L += ["", "**Errors handled**", ""] + [f"- {x}" for x in rn.errors]
    L += ["", "**Facts behind the insights**", ""]
    L += [f"- **{f['id']}** ({f['confidence']}, n={f['postings_count']}): {f['statement']}" for f in b.facts]
    return "\n".join(L) + "\n"
