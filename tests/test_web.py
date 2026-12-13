"""The web API drives the same graph: start, pause, resume, fetch the brief."""

import time

from fastapi.testclient import TestClient

from scout import web


def _wait(client, tid, until=("waiting", "done", "error"), timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/runs/{tid}").json()
        if job["status"] in until:
            return job
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_web_pause_and_resume(runner, monkeypatch):
    monkeypatch.setattr(web, "runner", runner)
    client = TestClient(web.app)

    assert client.post("/api/runs", json={"role": " ", "location": "Texas"}).status_code == 422

    tid = client.post("/api/runs", json={"role": "Engineer", "location": "Texas", "user_id": "t"}).json()["thread_id"]
    job = _wait(client, tid)
    assert job["status"] == "waiting" and job["interrupt"]["kind"] == "clarify"
    assert client.post(f"/api/runs/{tid}/resume", json={"value": {"discipline": "Software", "area": "Austin"}}).status_code == 200
    job = _wait(client, tid, until=("done", "error"))
    assert job["status"] == "done", job.get("error")
    assert "<table>" in job["html"]
    assert client.get(f"/api/runs/{tid}/brief.json").json()["role"] == "Software Engineer"
    assert client.post(f"/api/runs/{tid}/resume", json={"value": "x"}).status_code == 409
    assert "graph TD" in client.get("/api/graph").text
