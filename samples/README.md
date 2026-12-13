# Sample runs

Two real runs against the live Adzuna API and `gpt-4.1-mini`, made with the CLI. Each folder has:

- `brief.json`: the structured brief (the `MarketBrief` Pydantic model)
- `brief.md`: the same brief, rendered for humans
- `transcript.md`: every step the graph took, each pause payload, and the exact answers it resumed with

| | Clear request | Ambiguous request |
|---|---|---|
| Folder | [`01-data-analyst-bangalore`](01-data-analyst-bangalore/) | [`02-engineer-texas`](02-engineer-texas/) |
| Command | `scout "Data Analyst" "Bangalore"` | `scout "Engineer" "Texas" --review-plan` |
| Pauses | None: went straight through | 1. Clarify: *which engineering discipline?* → Software Engineer; *one city or all of Texas?* → Whole Texas region. 2. Approve the search plan → approved |
| Postings | Adzuna lists 63; 51 analysed; 36 relevant | Adzuna lists 1,258; 122 analysed; 121 relevant |
| Pay | Only 3 disclosed → no band recommended (honest gap) | 36 disclosed (85 Adzuna estimates excluded) → $129,025–$169,650 |
| Outlook | Competitive | Competitive |

Both runs were made in **budget mode** (`SCOUT_MAX_TOOL_CALLS=3`, `SCOUT_MAX_PAGES_PER_CALL=1`), because the
Adzuna key was on a 25-call trial. So each run fetched one page of 50 per title, and analysed a sample of the
market. The brief always states the full market size Adzuna reports next to the sample size.

The ambiguous request can also take a second clarifying round: answering "Specific city" without naming
one makes the agent re-assess and ask *which city?* (round 2). Try it with
`scout "Engineer" "Texas"` and answer *Software Engineer*, *Specific city*, then *Austin*. The two-round
cap is tested in `tests/test_graph.py::test_vague_answers_stop_after_two_rounds`.
