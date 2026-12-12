"""Run the agent from the terminal.

    python -m scout.cli --request "Software Engineer, remote" --out runs/engineers
    python -m scout.cli --request "Analyst" --answers samples/ambiguous_analyst_remote/answers.json --out runs/analyst
    python -m scout.cli --request "..." --interactive

With Adzuna keys, the same commands take a city: "Data Analyst in Bangalore".

The loop below is the whole point of the checkpointer: when the graph pauses, we read
the questions, collect answers, and send them back with Command(resume=...). The graph
picks up at the same node with its state intact.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from .config import ConfigError, Settings
from .graph import build_graph
from .llm import OpenAIChat
from .schemas import Posting
from .storage import Store
from .tools import make_jobs_tool

INITIAL = {"api_errors": [], "batch_extractions": [], "log": []}


def _ask(payload: dict) -> dict:
    print("\nThe agent needs a few answers before it can search:")
    answers: dict = {}
    for question in payload.get("questions", []):
        print(f"\n  {question.get('question')}")
        print(f"  (why: {question.get('why_it_matters')})")
        answers[question.get("field", "answer")] = input("  > ").strip()
    return answers


def _write_outputs(out_dir: Path, state: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if state.get("brief"):
        (out_dir / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False) + "\n")
    if state.get("brief_markdown"):
        (out_dir / "brief.md").write_text(state["brief_markdown"])
    if state.get("stats"):
        (out_dir / "stats.json").write_text(json.dumps(state["stats"], indent=2) + "\n")

    questions = state.get("questions") or []
    lines = ["# Questions the agent asked", ""]
    if not questions:
        lines.append("None. The request was specific enough to search straight away.")
    for question in questions:
        lines.append(f"- **{question.get('question')}**  ")
        lines.append(f"  why it mattered: {question.get('why_it_matters')}  ")
        lines.append(f"  answered: {json.dumps((state.get('answers') or {}).get(question.get('field'), ''))}")
    (out_dir / "questions.md").write_text("\n".join(lines) + "\n")

    postings = state.get("postings") or []
    with (out_dir / "postings.jsonl").open("w") as handle:
        for posting in postings:
            handle.write(json.dumps(posting, ensure_ascii=False) + "\n")

    (out_dir / "run_log.md").write_text("# Run log\n\n" + "\n".join(f"- {line}" for line in state.get("log", [])) + "\n")


def run(
    request_text: str,
    answers: dict | None = None,
    out_dir: Path | None = None,
    interactive: bool = False,
    settings: Settings | None = None,
    llm=None,
    jobs_tool=None,
    thread_id: str | None = None,
) -> dict:
    settings = settings or Settings.from_env()
    store = Store(settings.cache_path)
    llm = llm or OpenAIChat(settings.model, settings.openai_api_key)
    jobs_tool = jobs_tool or make_jobs_tool(settings, store)
    app = build_graph(llm, jobs_tool, settings)

    thread_id = thread_id or f"run-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
    store.start_run(thread_id, request_text)

    state = app.invoke({**INITIAL, "run_id": thread_id, "request_text": request_text}, config)

    while True:
        interrupts = state.get("__interrupt__") or []
        if not interrupts:
            break
        payload = interrupts[0].value
        kind = payload.get("kind") if isinstance(payload, dict) else "clarify"
        if kind == "plan_approval":
            resume: dict = {"approve": True}
        elif answers:
            resume = answers
        elif interactive:
            resume = _ask(payload)
        else:
            raise SystemExit(
                "This request needs answers to clarifying questions. "
                "Pass --answers answers.json or --interactive."
            )
        state = app.invoke(Command(resume=resume), config)

    if state.get("plan"):
        store.save_plan(thread_id, state["plan"])
    if state.get("postings"):
        store.save_postings(thread_id, [Posting(**p) for p in state["postings"]])
    if out_dir:
        _write_outputs(Path(out_dir), state)
    store.close()
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("--request", required=True, help='e.g. "Data Analyst in Bangalore"')
    parser.add_argument("--answers", help="JSON file of answers, keyed by question field")
    parser.add_argument("--out", help="directory for brief.json, brief.md and the run evidence")
    parser.add_argument("--interactive", action="store_true", help="answer the questions at the prompt")
    args = parser.parse_args(argv)

    answers = json.loads(Path(args.answers).read_text()) if args.answers else None
    try:
        state = run(args.request, answers=answers, out_dir=Path(args.out) if args.out else None,
                    interactive=args.interactive)
    except ConfigError as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    brief = state.get("brief") or {}
    print("\n" + (state.get("brief_markdown") or "No brief was produced."))
    print(f"\nOutlook: {brief.get('hiring_outlook', 'n/a')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
