"""The LangGraph StateGraph: nodes, edges, and the two routing decisions.

    START → intake → assess_request ─(clear?)─ no ─→ ask_clarification ⏸ ─→ assess_request
                                      └─ yes ─→ plan_search ─(review?)─→ review_plan ⏸ ─→ fetch_postings
                                                             └──────────────────────────→ fetch_postings
    fetch_postings ─(enough?)─ too few, retries left ─→ broaden_search ─→ fetch_postings
                    └─ yes / retries used ─→ prepare_analysis ─(Send × N)─→ analyse_batch ─→ merge_analysis
    merge_analysis → write_brief → END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutContext, ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("ask_clarification", nodes.ask_clarification)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: request clear? If not, pause and ask, then re-assess with the answers.
    g.add_conditional_edges("assess_request", nodes.route_after_assess, ["ask_clarification", "plan_search"])
    g.add_edge("ask_clarification", "assess_request")
    # Optional second pause: approve or edit the search plan.
    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["review_plan", "fetch_postings"])
    g.add_edge("review_plan", "fetch_postings")
    # Decision 2: enough postings? If not, broaden and fetch again (at most twice).
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch, ["broaden_search", "prepare_analysis"])
    g.add_edge("broaden_search", "fetch_postings")
    # Map-reduce: fan out one analyse_batch per batch (Send API), then merge.
    g.add_conditional_edges("prepare_analysis", nodes.fan_out_batches, ["analyse_batch", "merge_analysis"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver(), store=store)
