"""Start and resume runs. Shared by the CLI and the web app.

A run lives on a thread_id. The checkpointer saves the state after every step, so when the
graph pauses at interrupt(), we return the question to the caller; later, resume() continues
the SAME thread with Command(resume=answer) and the graph picks up exactly where it stopped.
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from .config import get_settings
from .graph import build_graph
from .schemas import HiringRequest
from .state import ScoutContext, initial_state

StepCallback = Callable[[str, dict], None]


def open_store(path: str | None = None) -> SqliteStore:
    """Long-term memory (user preferences) that survives restarts, unlike the checkpointer."""
    p = Path(path or get_settings().store_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(p, check_same_thread=False, isolation_level=None))
    store.setup()
    return store


class ScoutRunner:
    def __init__(self, checkpointer=None, store=None):
        self.store = store if store is not None else open_store()
        # MemorySaver keeps paused runs in memory: enough for one process (CLI or one web worker).
        self.graph = build_graph(checkpointer or MemorySaver(), self.store)

    def start(self, request: dict, *, review_plan: bool = False, user_id: str = "default",
              thread_id: str | None = None, on_step: StepCallback | None = None) -> dict:
        req = HiringRequest(**request)  # raises a clear validation error before anything runs
        thread_id = thread_id or uuid.uuid4().hex[:12]
        return self._run(initial_state(req.model_dump(), review_plan), thread_id, user_id, on_step)

    def resume(self, thread_id: str, value: Any, *, user_id: str = "default", on_step: StepCallback | None = None) -> dict:
        config = self._config(thread_id)
        if not self.graph.get_state(config).interrupts:
            raise ValueError(f"Run {thread_id} is not waiting for input")
        return self._run(Command(resume=value), thread_id, user_id, on_step)

    def state(self, thread_id: str) -> dict:
        return self.graph.get_state(self._config(thread_id)).values

    @staticmethod
    def _config(thread_id: str) -> dict:
        # recursion_limit is a safety net on top of the explicit retry caps in the graph.
        return {"configurable": {"thread_id": thread_id}, "max_concurrency": 6, "recursion_limit": 60}

    def _run(self, graph_input: Any, thread_id: str, user_id: str, on_step: StepCallback | None) -> dict:
        config = self._config(thread_id)
        for chunk in self.graph.stream(graph_input, config, context=ScoutContext(user_id=user_id), stream_mode="updates"):
            for node, update in chunk.items():
                if node != "__interrupt__" and on_step:
                    on_step(node, update or {})
        snap = self.graph.get_state(config)
        if snap.interrupts:
            return {"thread_id": thread_id, "status": "waiting", "interrupt": snap.interrupts[0].value}
        v = snap.values
        return {"thread_id": thread_id, "status": "done", "brief": v.get("brief"), "markdown": v.get("brief_markdown")}


def describe_step(node: str, update: dict) -> str:
    """One human-readable line per step, for progress output."""
    match node:
        case "intake":
            return "Read the request" + (f" ({'; '.join(update.get('notes', []))})" if update.get("notes") else "")
        case "assess_request":
            a = update.get("assessment", {})
            return (f"Request is clear: {a.get('resolved_role')} in {a.get('resolved_location')} ({a.get('country')})"
                    if a.get("is_clear") else f"Request is ambiguous: {', '.join(a.get('ambiguities', []))}")
        case "ask_clarification":
            return f"Got answers (round {update.get('clarify_rounds')})"
        case "plan_search":
            p = update.get("search_plan", {})
            return f"Planned search: {p.get('title_variants')} in {p.get('where')} ({p.get('country')}), last {p.get('max_days_old')} days"
        case "review_plan":
            return "Search plan reviewed"
        case "fetch_postings":
            return (f"Fetch attempt {update.get('fetch_attempts')}: {sum(e['returned'] for e in update.get('search_log', []))} returned, "
                    f"{len(update.get('postings', []))} unique so far, {update.get('matched_count')} matching the role")
        case "broaden_search":
            return "Too few postings, broadening: " + (update.get("notes") or [""])[0].split("broadened the search. ")[-1]
        case "prepare_analysis":
            return f"Analysing {len(update.get('analysis_postings', []))} postings in batches"
        case "analyse_batch":
            r = (update.get("batch_results") or [{}])[0]
            return f"  batch {r.get('batch_id')}: {sum(e['is_relevant'] for e in r.get('extractions', []))} relevant" + (f" (error: {r['error']})" if r.get("error") else "")
        case "merge_analysis":
            st = update.get("market_stats", {})
            return f"Merged: {st.get('relevance', {}).get('relevant')} relevant postings, {len(update.get('facts', []))} facts"
        case "write_brief":
            return "Brief written"
    return node
