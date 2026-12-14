# Talent Market Scout: write-up

Live demo: https://talent-market-scout-uhtj.onrender.com/ · Code: https://github.com/iamaswinth/talent-market-scout

## Architecture

The agent is a LangGraph `StateGraph` with 11 nodes and a typed `ScoutState` (field-by-field table in the
README). The rule I designed around: **the LLM judges, code counts.** The model decides whether a request
is clear, which titles to search, whether a posting is really the role, which skills it names, and how to
word the brief. Python computes every number: posting counts, median and middle-50% pay, the share of
postings that disclose pay, and skill frequencies. A CSM has to defend these numbers to a client, so they
must be reproducible, and LLMs are unreliable at counting.

To keep the brief honest, analysis produces numbered **facts** (e.g. from the Texas sample, *F8: Disclosed pay: median
$148,750 per year, middle 50% $129,025–$169,650*, resting on 36 postings), and the brief writer must cite fact IDs for every insight. Code then sets each insight's
confidence and evidence count from the facts it cites, drops insights that cite nothing, and flags numbers
that don't appear in the cited facts.

Both required decisions are conditional edges driven by plain functions of the state:
**request clear?** (`assess_request` → ask or plan) and **enough postings?** (`fetch_postings` → broaden
or analyse). "Enough" is 30 title-matched postings: the same threshold that earns a High confidence tag,
so the retry loop and the confidence model agree. Analysis fans out with the **`Send` API**, one task per
batch of 25 postings, and the results merge through an `operator.add` reducer. Every LLM output is a
Pydantic model (`with_structured_output`), with retry and a fallback model; if the brief writer still
fails, a rule-based brief is built from the facts, so a run always ends with a brief.

## Human in the loop

The graph pauses in up to two places:
1. **Clarify** (`ask_clarification`): when the request is ambiguous ("Engineer, Texas"), `interrupt()`
   returns 1–3 questions with quick-pick options. The run is checkpointed by `MemorySaver` under its
   `thread_id`; `Command(resume=answers)` on the same thread continues from the pause, and the answers are
   added to the state. The graph then **re-assesses** the request, so a vague answer gets one sharper
   follow-up; after two rounds it proceeds with its best interpretation and records the assumption.
2. **Approve the plan** (optional, `review_plan`): the user approves or edits titles, location and date
   window before any API calls are made.

Generating the questions (an LLM call) and pausing are separate nodes on purpose: a resumed node re-runs
from its first line, so combining them would call the LLM twice and could change the questions between
the pause and the resume.

A LangGraph **Store** (SQLite) remembers each user's preferred currency across runs and restarts.

## Failure modes (honest)

What I saw in the two sample runs:

- **Snippets, not full postings.** Adzuna returns exactly 500 characters per posting, often just the company
  introduction. Only 12 of 36 relevant Bangalore postings named any skill. I measure skill shares against the
  postings that name skills and say so, but the skill picture is thin, and the brief tags it Low.
- **Pay is often undisclosed.** In Bangalore only 3 of 36 postings published pay, so the agent refused to
  recommend a band. In Texas, 85 of 121 postings carried only an Adzuna *estimated* salary. I exclude those,
  which leaves an honest sample of 36.
- **No supply data.** Postings measure demand, not how many candidates exist. Both samples came out
  "Competitive" on demand signals (volume, recency, employer spread). It is a judgement, not a measurement.
- **Big employers dominate small samples.** In one Austin run Oracle had 27 of 84 postings, which pulled the
  salary band toward Oracle's pay ranges. The brief shows employer concentration so a reader can judge this.
- **The model isn't fully repeatable.** Even at temperature 0, the order of quick-pick options changed between
  runs. Code-side guardrails (country pinning, call caps, re-assessment, the two-round cap) keep the flow
  stable, but a scripted answer like "option 2" can mean something different next time.
- **Numbers right, adjectives wrong.** A live "Flutter Developer, Bangalore" run found only 10 relevant
  postings, each from a different employer. Every fact was correct, but the model still wrote "moderate
  demand" and "some employer concentration". Code guards the numbers; it does not yet guard the wording.
- **Pay-period detection is a heuristic.** An unusually low annual salary can be misread as monthly.
- **Paused runs live in memory.** A restart loses them; production would use `PostgresSaver`.

## What's next

- Fetch the full posting text for a sample of postings, to get better skill counts.
- Add a supply signal (e.g. candidate counts from a talent database) so the outlook isn't demand-only.
- Track the same role over time (weekly snapshots) to show trends, not one moment.
- An evaluation set: hand-labelled postings to measure relevance and skill-extraction accuracy.
- A Postgres checkpointer and a job queue, so the web app can scale beyond one process.
