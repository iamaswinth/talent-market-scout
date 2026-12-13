"""Command-line interface.

    uv run scout "Data Analyst" "Bangalore"
    uv run scout "Engineer" "Texas" --review-plan --save samples/engineer-texas

When the agent pauses, the CLI asks your answers in the terminal and resumes the same run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import ScoutRunner, describe_step


def _ask(prompt: str) -> str:
    print(prompt, end="", flush=True, file=sys.stderr)
    line = sys.stdin.readline()
    if not line:  # stdin closed
        return ""
    line = line.rstrip("\n")
    if not sys.stdin.isatty():
        print(line, file=sys.stderr)  # echo piped answers so the transcript reads naturally
    return line


def answer_clarify(payload: dict) -> dict:
    print(f"\n⏸  The agent needs more detail (round {payload['round']}): {', '.join(payload.get('ambiguities', []))}", file=sys.stderr)
    answers = {}
    for q in payload["questions"]:
        print(f"\n  {q['question']}", file=sys.stderr)
        for i, opt in enumerate(q.get("options", []), 1):
            print(f"    {i}. {opt}", file=sys.stderr)
        raw = _ask("  Your answer (number or text, Enter to skip): ").strip()
        opts = q.get("options", [])
        answers[q["id"]] = opts[int(raw) - 1] if raw.isdigit() and 0 < int(raw) <= len(opts) else raw
    return answers


def answer_plan(payload: dict) -> dict:
    plan = payload["plan"]
    print("\n⏸  Review the search plan:", file=sys.stderr)
    print(f"    titles:       {', '.join(plan['title_variants'])}", file=sys.stderr)
    print(f"    location:     {plan['where']} ({plan['country']})", file=sys.stderr)
    print(f"    last N days:  {plan['max_days_old']}", file=sys.stderr)
    print(f"    why:          {plan['rationale']}", file=sys.stderr)
    if _ask("  Approve? [Y/e(dit)]: ").strip().lower() not in ("e", "edit"):
        return {"action": "approve"}
    edits: dict = {}
    if t := _ask("  Titles (comma-separated, Enter to keep): ").strip():
        edits["title_variants"] = [x.strip() for x in t.split(",") if x.strip()]
    if w := _ask("  Location (Enter to keep): ").strip():
        edits["where"] = w
    if d := _ask("  Last N days (Enter to keep): ").strip():
        edits["max_days_old"] = int(d) if d.isdigit() else plan["max_days_old"]
    return {"action": "edit", "plan": edits}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scout", description="Talent Market Scout: hiring request in, market brief out.")
    ap.add_argument("role")
    ap.add_argument("location")
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"])
    ap.add_argument("--currency", help="Show pay in this currency too (remembered for next runs)")
    ap.add_argument("--notes", help="Any other detail for the request")
    ap.add_argument("--user", default="default", help="User id for remembered preferences")
    ap.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    ap.add_argument("--save", metavar="DIR", help="Write brief.json, brief.md and transcript.md here")
    args = ap.parse_args(argv)

    request = {k: v for k, v in {
        "role": args.role, "location": args.location, "seniority": args.seniority,
        "work_mode": args.work_mode, "currency": args.currency, "notes": args.notes,
    }.items() if v}

    transcript: list[str] = [f"# Run transcript\n\nRequest: `{json.dumps(request)}`\n", "## Steps\n"]

    def on_step(node: str, update: dict) -> None:
        line = describe_step(node, update)
        transcript.append(f"- {line}")
        print(f"• {line}", file=sys.stderr)

    runner = ScoutRunner()
    result = runner.start(request, review_plan=args.review_plan, user_id=args.user, on_step=on_step)
    while result["status"] == "waiting":
        payload = result["interrupt"]
        answer = answer_clarify(payload) if payload["kind"] == "clarify" else answer_plan(payload)
        transcript.append(f"\n**Paused ({payload['kind']})**\n\n```json\n{json.dumps(payload, indent=2)}\n```\n\n"
                          f"**Resumed with**\n\n```json\n{json.dumps(answer, indent=2)}\n```\n")
        result = runner.resume(result["thread_id"], answer, user_id=args.user, on_step=on_step)

    print(result["markdown"])
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False))
        (out / "brief.md").write_text(result["markdown"])
        (out / "transcript.md").write_text("\n".join(transcript) + "\n")
        print(f"\nSaved to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
