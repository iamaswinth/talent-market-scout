# Talent Market Scout

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed talent market brief: how many jobs are open, what
they pay, which skills employers want, and how hard the role will be to hire.

It asks the user when the request is ambiguous, pulls live postings from the Adzuna jobs API through
tool calling, analyses them in parallel batches, and writes a structured brief (JSON + Markdown) in which
**every number is computed in code from real postings**.

- **Live demo:** https://talent-market-scout-uhtj.onrender.com/ (free hosting: the first visit after an idle spell takes about a minute while the server wakes)
- **CLI:** `uv run scout "Engineer" "Texas"`
- **Web UI:** `uv run uvicorn scout.web:app`, then open http://localhost:8000
- **Samples:** [`samples/`](samples/) has a clear and an ambiguous run, with the questions asked
- **Write-up:** [`WRITEUP.md`](WRITEUP.md)

---

## How it works

```mermaid
flowchart TD
    S([start]) --> intake[intake<br/><small>validate, load saved currency</small>]
    intake --> assess{assess_request<br/><small>LLM: is it clear?</small>}
    assess -- no --> ask[/ask_clarification<br/>⏸ interrupt: 1-3 questions/]
    ask -- resume with answers --> assess
    assess -- yes --> plan[plan_search<br/><small>LLM: title variants, place, dates</small>]
    plan -- review on --> review[/review_plan<br/>⏸ interrupt: approve or edit/]
    plan -- review off --> fetch
    review --> fetch[fetch_postings<br/><small>LLM calls search_jobs tool, code dedupes</small>]
    fetch -- too few, retries left --> broaden[broaden_search<br/><small>max 2 retries</small>]
    broaden --> fetch
    fetch -- enough, or retries used --> prep[prepare_analysis]
    prep -- Send × N batches --> batch[analyse_batch<br/><small>LLM: relevant? skills?</small>]
    batch --> merge[merge_analysis<br/><small>code: counts, pay, skills, facts</small>]
    merge --> brief[write_brief<br/><small>LLM writes, code fills numbers</small>]
    brief --> E([market brief])
```

**The core design rule: the LLM judges, code counts.** The model decides whether a request is clear,
which titles to search, whether a posting is really the role, which skills a posting names, and how to
word the brief. Plain Python computes every number: posting counts, salary median and middle 50%,
the share of postings that disclose pay, and skill frequencies. The brief writer receives numbered
**facts** and must cite fact IDs for every insight; code then sets each insight's confidence and evidence
count from the facts it cites, and drops insights that cite nothing.

### Graph state

[`src/scout/state.py`](src/scout/state.py) defines `ScoutState` (a `TypedDict`). Fields marked *log* use an
`operator.add` reducer, so updates are appended rather than replaced. That is what lets parallel batches
write results at the same time.

| Field | Written by | Purpose |
|---|---|---|
| `request` | intake | The hiring request: role, location, seniority, work mode, currency, notes |
| `review_plan` | input | Whether to pause for plan approval |
| `currency` | intake | Preferred currency: from the request, or remembered from earlier runs |
| `assessment` | assess_request | The latest `ClarityAssessment`: clear or not, questions, resolved role/place/country |
| `clarify_rounds` | ask_clarification | Times we paused to ask (capped at 2) |
| `clarifications` | ask_clarification | *log* of questions and answers |
| `search_plan` | plan_search, review_plan, broaden_search | The current `SearchPlan` |
| `plan_history` | same | *log* of every plan used |
| `postings` | fetch_postings | All fetched postings, normalised and de-duplicated across attempts |
| `postings_fetched_raw` | fetch_postings | Rows returned before de-duplication |
| `matched_count` | fetch_postings | Postings whose title matches the plan: the "enough?" number |
| `fetch_attempts` | fetch_postings | 1 for the first fetch, up to 3 after two broadenings |
| `search_log` | fetch_postings | *log* of every tool call: arguments and result count |
| `analysis_postings` | prepare_analysis | The postings sent to the LLM, newest first |
| `batch_results` | analyse_batch | *log* written in parallel: relevance and skills per posting |
| `market_stats`, `facts` | merge_analysis | Computed numbers, and the numbered facts derived from them |
| `brief`, `brief_markdown` | write_brief | The output, as JSON and Markdown |
| `notes`, `errors` | all | *logs* of assumptions and handled failures, shown in the run notes |

### The two routing decisions

Both live in the graph as conditional edges ([`src/scout/graph.py`](src/scout/graph.py)), and both are plain
functions of the state ([`src/scout/nodes.py`](src/scout/nodes.py)):

1. **Request clear?** (`route_after_assess`) The LLM produces a `ClarityAssessment`; if it isn't clear the
   graph goes to `ask_clarification`, which pauses with `interrupt()`. On `Command(resume=answers)` the
   answers are added to the state and the request is **assessed again**, so a vague answer
   ("not sure") can trigger one sharper follow-up. After 2 rounds the agent proceeds with its best
   interpretation and records the assumption.
2. **Enough postings?** (`route_after_fetch`) Enough means 30 postings whose title matches the plan, the
   same count that earns a "High" confidence tag. If there are fewer, `broaden_search` widens the plan
   (more title variants, longer date window, wider area) and the graph fetches again, **at most twice**.
   Then it continues with what it has, and the brief says so.

### Human in the loop

- `assess_request` (which calls the LLM) and `ask_clarification` (which calls `interrupt()`) are separate
  nodes on purpose. When a paused node resumes it **re-runs from its first line**, so generating the
  questions in the same node would call the LLM twice and could change the questions.
- A `MemorySaver` checkpointer saves the state after every step under a `thread_id`; resuming with
  `Command(resume=...)` on the same `thread_id` continues exactly where the run stopped.
- **Optional second pause:** with `--review-plan` (or the checkbox in the UI), `review_plan` shows the
  search plan before any API calls; the user approves it or edits titles, location and date range.

### Tool calling

`search_jobs` ([`src/scout/tools.py`](src/scout/tools.py)) is a LangChain `@tool` bound to the model with
`bind_tools`. In `fetch_postings` the model reads the plan and decides which calls to make (one per title
variant, how many pages); code executes them in parallel. The tool uses
`response_format="content_and_artifact"`: the model sees a one-line summary, and the raw postings go to code
as the artifact. Guardrails: at most 6 calls per attempt, every call pinned to the plan's country, and if
the model makes no calls the plan's searches run directly.

### Structured output

Every LLM step returns a Pydantic model through `with_structured_output`
([`src/scout/schemas.py`](src/scout/schemas.py)): `ClarityAssessment`, `SearchPlan`, `BatchExtraction` and
`BriefDraft`. `Literal` types make invalid ratings impossible. The final `MarketBrief` is assembled in code
from the `BriefDraft` and the computed statistics.

Each structured call retries on malformed output and then falls back to a second model
(`SCOUT_FALLBACK_MODEL`). If the brief writer still fails, a rule-based brief is produced from the facts.

### Analysis

- **Batches:** postings are split into batches of 25 and analysed **in parallel with the `Send` API**
  (map-reduce); results merge through the `batch_results` reducer. Any number of postings works, up to a
  cost cap of 600.
- **Relevance:** two filters. Code keeps postings whose title contains a planned title (ignoring seniority
  words), then the LLM rejects postings for a different job.
- **Pay:** only salaries the employer published. Adzuna adds *estimated* salaries to postings without one
  (`salary_is_predicted`), and these are excluded and counted separately. Hourly and monthly figures are
  detected by size and annualised (hourly × 2080, monthly × 12); implausible values are dropped. The
  result is the median and middle 50% (25th–75th percentile), in the market's currency, per year.
- **Skills:** the LLM extracts skills a posting explicitly names; code merges variants
  ("Postgres" → "PostgreSQL") and counts each skill **once per posting**.
- **Confidence tags** ([`analysis.py`](src/scout/analysis.py) `confidence_for`): High = 30+ postings behind
  the fact; Medium = 10–29; Low = under 10. Two extra rules: salary facts are capped at Medium when under 25%
  of postings disclose pay (the employers that publish pay may not be representative), and a skill named
  in fewer than 3 postings is always Low (one employer's quirk is not a pattern), while High needs 10+
  mentions. An insight takes the **weakest** confidence and the **smallest** evidence count among the
  facts it cites; the model's output schema has no confidence field at all.

### Long-term memory

A LangGraph **Store** (`SqliteStore`, at `.data/store.sqlite`) remembers each user's preferred currency
across runs and restarts. Pass `--currency USD` once; later runs for the same `--user` also show the salary
band converted to USD (at a fixed, clearly labelled reference rate). The web UI keeps a per-browser user id.

---

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/iamaswinth/talent-market-scout.git
cd talent-market-scout
uv sync
cp .env.example .env   # then add your keys
```

Keys needed in `.env`:
- `OPENAI_API_KEY`: or set `SCOUT_MODEL` to any LangChain provider string (e.g. `anthropic:...`) and its key.
- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`: free at https://developer.adzuna.com

## Run it

**Command line:** answers to the agent's questions are typed in the terminal.

```bash
uv run scout "Data Analyst" "Bangalore"
uv run scout "Engineer" "Texas" --review-plan
uv run scout "Backend Developer" "London" --seniority senior --currency USD --save samples/my-run
```

**Web UI:**

```bash
uv run uvicorn scout.web:app
# open http://localhost:8000
```

The page has one composer (role and location; seniority, work mode, currency and notes under "More
options"), a live tracker of the six stages (Request, Clarify, Plan, Fetch, Analyse, Brief), and, when the
graph pauses, the questions or the plan to approve. The brief is drawn from its JSON as a dashboard:
outlook, market size, median pay and top skills as cards, then the summary, recommendations, insights
(each fact ID jumps to the fact behind it), a skills chart, and folded market detail, run notes and facts.

| Endpoint | Purpose |
|---|---|
| `POST /api/runs` | Start a run (`role`, `location`, optional fields, `review_plan`, `user_id`) |
| `GET /api/runs/{id}` | Status (`running` / `waiting` / `done` / `error`), steps so far, the pause payload, the brief |
| `POST /api/runs/{id}/resume` | Answer a pause: `{"value": ...}` |
| `GET /api/runs/{id}/brief.json`, `/brief.md` | Download the brief |
| `GET /api/graph` | The graph as Mermaid text |

**Tests:** 22 tests run offline, with a fake LLM and a fake jobs API.

```bash
uv run pytest
```

They cover the clear path, pause and resume, vague answers, the broaden-and-retry loop, more than 200
postings, API failures, plan editing, the remembered currency, the LLM-failure fallback, and the web API.

## Project layout

```
src/scout/
  graph.py      the StateGraph: nodes, edges, routing
  nodes.py      one function per step, plus the routing functions
  state.py      typed state and per-run context
  schemas.py    Pydantic models (LLM outputs and the final brief)
  prompts.py    every prompt in one place
  tools.py      Adzuna client, the search_jobs @tool, dedupe and title matching
  analysis.py   salary, demand and skill statistics; facts; confidence rules
  skills.py     skill-name normalisation
  llm.py        model factory with retry and fallback
  render.py     brief → Markdown
  runner.py     start/resume runs (used by the CLI and the web app)
  cli.py        command-line interface
  web.py        FastAPI app; static/index.html is the UI
tests/          offline tests with fakes
samples/        two real runs
```

## Known limitations

- **Demand only, no supply.** Job postings show how many employers are hiring, not how many candidates
  exist. The hiring outlook is inferred from demand signals (volume, recency, number of employers), and
  the brief says so.
- **Short descriptions.** Adzuna returns a snippet of each posting, not the full text, so skill counts are
  lower than the real frequency. They are reliable for ranking, less so as absolute shares.
- **Pay disclosure bias.** Often a minority of postings publish pay; the band describes those employers.
- **Period detection is a heuristic.** A very low annual salary can be mistaken for a monthly one.
- **Single country per run.** "Remote, anywhere" is searched within one country.
- **Paused runs live in memory.** `MemorySaver` loses paused runs if the process restarts (preferences
  survive, because they're in the SQLite store). A production setup would use `SqliteSaver` or `PostgresSaver`.
- **Currency conversion** uses fixed reference rates, not live FX.
- **Big employers dominate small samples.** If one employer posts many similar roles, its pay ranges pull
  the median toward its own. The brief shows employer concentration so a reader can judge this.
- **Market size can come from a widened search.** The market-size fact uses the largest total Adzuna
  reports across the run's searches. After broadening, that can be a wider title (a "Flutter Developer"
  run reported 11 postings for "Mobile Developer" over 90 days). The fact names the title and window;
  the dashboard card does not yet.
- **Wording can overstate thin data.** The numbers are computed, but adjectives come from the model. With
  10 postings and every employer posting once, the facts were right, yet the model called the market
  "moderate demand" with "employer concentration" (the "top 5 = 50%" fact is true but misleading when all
  employers tie at one posting).
- **Adzuna's coverage varies by country.** It lists far fewer Indian postings than US ones (63 Data
  Analyst postings in Bangalore over 30 days, vs 1,258 Software Engineer postings in Texas).

## API budget

Each Adzuna page of 50 results is one API call. Two things keep usage low:
- **Response cache:** identical searches are served from `.data/adzuna_cache/` for 24 hours
  (`SCOUT_CACHE_HOURS`), so re-running a request costs no calls. With temperature 0 the model makes the
  same searches for the same request, so repeats hit the cache.
- **Caps:** `SCOUT_MAX_TOOL_CALLS` (searches per attempt) and `SCOUT_MAX_PAGES_PER_CALL`. The samples were
  made with 3 and 1 (at most 9 calls per run, usually 3), because the key was on a 25-call trial.

## Deployment

The live demo runs on Render's free plan from the [`Dockerfile`](Dockerfile) (see [`render.yaml`](render.yaml)):
one web service, health check `/healthz`, and `OPENAI_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` set as
environment variables in the Render dashboard (never in the repo). `SCOUT_MAX_TOOL_CALLS=3` and
`SCOUT_MAX_PAGES_PER_CALL=1` keep each run inside the Adzuna trial budget.

It runs as a single instance on purpose: runs in progress and paused runs live in the process's memory
(`MemorySaver` and the job table), so a second instance could not resume them. The free plan sleeps after
15 idle minutes, which also clears unfinished runs and the posting cache. A production version would use a
database-backed checkpointer and store (for example Postgres) so runs survive restarts and can scale out.
