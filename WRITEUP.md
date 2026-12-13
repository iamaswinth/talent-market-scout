# Talent Market Scout: write-up

## Architecture

The agent is a LangGraph `StateGraph` with 11 nodes and a typed `ScoutState` (field-by-field table in the
README). The rule I designed around: **the LLM judges, code counts.** The model decides whether a request
is clear, which titles to search, whether a posting is really the role, which skills it names, and how to
word the brief. Python computes every number: posting counts, median and middle-50% pay, the share of
postings that disclose pay, and skill frequencies. A CSM has to defend these numbers to a client, so they
must be reproducible, and LLMs are unreliable at counting.

To keep the brief honest, analysis produces numbered **facts** (e.g. *F7: SQL is requested in 61 of 112
postings (54%)*), and the brief writer must cite fact IDs for every insight. Code then sets each insight's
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

- **No supply data.** Postings measure demand, not how many candidates exist. "Hard to fill" vs
  "Competitive" is inferred from volume, recency and employer spread; it is a judgement, not a measurement.
- **Snippets, not full postings.** Adzuna returns about 500 characters per posting, so skill shares are
  undercounts. They are good for ranking, weak as absolute percentages.
- **Pay is often undisclosed.** When only a minority of postings publish pay, the band describes those
  employers. I exclude Adzuna's *estimated* salaries, which makes the sample smaller but honest.
- **Pay-period detection is a heuristic.** Hourly and monthly figures are recognised by their size; an
  unusually low annual salary can be misread as monthly.
- **Relevance depends on the LLM** for edge cases (e.g. "Data Analyst" vs "Data Entry Analyst"). The title
  filter catches the obvious noise, and the model decides the rest.
- **Paused runs live in memory.** A restart loses them; production would use `PostgresSaver`.

## What's next

- Fetch the full posting text for a sample of postings, to get better skill counts.
- Add a supply signal (e.g. candidate counts from a talent database) so the outlook isn't demand-only.
- Track the same role over time (weekly snapshots) to show trends, not one moment.
- An evaluation set: hand-labelled postings to measure relevance and skill-extraction accuracy.
- A Postgres checkpointer and a job queue, so the web app can scale beyond one process.
