"""Step 2: the human-in-the-loop pause.

`interrupt()` suspends the graph and hands the payload back to the caller. The run is
checkpointed against its thread_id, so `Command(resume=answers)` continues from this
exact point with state intact. Nothing here re-runs intake or re-fetches anything.
"""

from __future__ import annotations

import json

from langgraph.types import interrupt

from ..llm import ChatModel
from ..schemas import HiringRequest

from .intake import REFINE_SYSTEM


def clarify(state: dict) -> dict:
    payload = {
        "kind": "clarify",
        "request": state.get("request", {}),
        "questions": state.get("questions", []),
        "instruction": "Answer each question. The run resumes from here with your answers.",
    }
    answers = interrupt(payload)
    if not isinstance(answers, dict):
        answers = {"answers": answers}
    return {
        "answers": answers,
        "log": [f"clarify: paused, resumed with {len(answers)} answer(s)"],
    }


def refine(llm: ChatModel):
    def node(state: dict) -> dict:
        current = HiringRequest(**state["request"])
        prompt = (
            "Current request:\n"
            + json.dumps(current.model_dump(), indent=2)
            + "\n\nQuestions asked:\n"
            + json.dumps(state.get("questions", []), indent=2)
            + "\n\nUser's answers:\n"
            + json.dumps(state.get("answers", {}), indent=2)
        )
        updated = llm.structured(HiringRequest, REFINE_SYSTEM, prompt)
        return {
            "request": updated.model_dump(),
            "log": [f"refine: role={updated.role_title!r} location={updated.location!r} "
                    f"seniority={updated.seniority!r}"],
        }

    return node
