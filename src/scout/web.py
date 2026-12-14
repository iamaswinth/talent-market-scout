"""Minimal web UI: FastAPI backend + one static HTML page.

Runs execute in a background thread so the page can poll for live progress. When the graph
pauses, the page shows the questions (or the plan to approve), posts the answer to /resume,
and the same thread continues.

    uv run uvicorn scout.web:app --reload
"""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Literal

import markdown as md
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ValidationError

from .runner import ScoutRunner, describe_step
from .schemas import HiringRequest

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Talent Market Scout")
runner = ScoutRunner()
jobs: dict[str, dict[str, Any]] = {}
lock = threading.Lock()


class StartBody(BaseModel):
    role: str
    location: str
    seniority: str | None = None
    work_mode: Literal["remote", "onsite", "hybrid"] | None = None
    currency: str | None = None
    notes: str | None = None
    review_plan: bool = False
    user_id: str = "default"


class ResumeBody(BaseModel):
    value: Any


def step_meta(node: str, update: dict) -> str:
    """A few words per step for the page's stage tracker (the full sentence is in "text")."""
    try:
        match node:
            case "assess_request":
                return "clear" if update.get("assessment", {}).get("is_clear") else "needs detail"
            case "ask_clarification":
                return f"answered (round {update.get('clarify_rounds')})"
            case "plan_search":
                p = update.get("search_plan", {})
                return f"{len(p.get('title_variants', []))} titles, {p.get('max_days_old')} days"
            case "review_plan":
                return "approved"
            case "fetch_postings":
                return f"{update.get('matched_count')} matching"
            case "broaden_search":
                return "broadened"
            case "prepare_analysis":
                return f"{len(update.get('analysis_postings', []))} postings"
            case "analyse_batch":
                return f"batch {(update.get('batch_results') or [{}])[0].get('batch_id')} done"
            case "merge_analysis":
                return f"{update.get('market_stats', {}).get('relevance', {}).get('relevant')} relevant"
            case "write_brief":
                return "ready"
    except Exception:  # a label must never break a run
        pass
    return ""


def _execute(thread_id: str, fn) -> None:
    job = jobs[thread_id]

    def on_step(node: str, update: dict) -> None:
        with lock:
            job["steps"].append({"node": node, "text": describe_step(node, update), "meta": step_meta(node, update)})

    try:
        result = fn(on_step)
        with lock:
            job["status"] = result["status"]
            job["interrupt"] = result.get("interrupt")
            if result["status"] == "done":
                job["brief"] = result["brief"]
                job["markdown"] = result["markdown"]
                job["html"] = md.markdown(result["markdown"], extensions=["tables"])
    except Exception as e:  # surface the failure to the page instead of a hung spinner
        with lock:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def health() -> dict:
    return {"ok": True}


@app.get("/api/graph", response_class=PlainTextResponse)
def graph_mermaid() -> str:
    return runner.graph.get_graph().draw_mermaid()


@app.post("/api/runs")
def start(body: StartBody) -> dict:
    req = body.model_dump(exclude={"review_plan", "user_id"}, exclude_none=True)
    try:
        HiringRequest(**req)
    except ValidationError as e:
        raise HTTPException(422, f"Invalid request: {e.errors()[0]['loc'][0]} {e.errors()[0]['msg']}")
    thread_id = uuid.uuid4().hex[:12]
    jobs[thread_id] = {"thread_id": thread_id, "status": "running", "steps": [], "user_id": body.user_id, "request": req}
    threading.Thread(
        target=_execute,
        args=(thread_id, lambda cb: runner.start(req, review_plan=body.review_plan, user_id=body.user_id, thread_id=thread_id, on_step=cb)),
        daemon=True,
    ).start()
    return {"thread_id": thread_id}


@app.post("/api/runs/{thread_id}/resume")
def resume(thread_id: str, body: ResumeBody) -> dict:
    job = jobs.get(thread_id)
    if not job:
        raise HTTPException(404, "Unknown run")
    with lock:
        if job["status"] != "waiting":
            raise HTTPException(409, f"Run is {job['status']}, not waiting for input")
        job["status"], job["interrupt"] = "running", None
        job["steps"].append({"node": "resume", "text": "Resumed with your answer"})
    threading.Thread(
        target=_execute,
        args=(thread_id, lambda cb: runner.resume(thread_id, body.value, user_id=job["user_id"], on_step=cb)),
        daemon=True,
    ).start()
    return {"ok": True}


@app.get("/api/runs/{thread_id}")
def status(thread_id: str) -> JSONResponse:
    job = jobs.get(thread_id)
    if not job:
        raise HTTPException(404, "Unknown run")
    with lock:
        return JSONResponse({k: v for k, v in job.items() if k != "markdown"})


@app.get("/api/runs/{thread_id}/brief.md", response_class=PlainTextResponse)
def brief_md(thread_id: str) -> str:
    job = jobs.get(thread_id)
    if not job or "markdown" not in job:
        raise HTTPException(404, "No brief yet")
    return job["markdown"]


@app.get("/api/runs/{thread_id}/brief.json")
def brief_json(thread_id: str) -> JSONResponse:
    job = jobs.get(thread_id)
    if not job or "brief" not in job:
        raise HTTPException(404, "No brief yet")
    return JSONResponse(job["brief"], headers={"Content-Disposition": f'attachment; filename="brief-{thread_id}.json"'})
