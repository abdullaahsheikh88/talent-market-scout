"""Step 1: turn free text into a typed request, and decide whether it is clear enough."""

from __future__ import annotations

import json

from ..llm import ChatModel
from ..schemas import ClarityCheck, HiringRequest

INTAKE_SYSTEM = """You convert a hiring request into structured fields.

Rules:
- role_title: the job title as asked for, with location and seniority words removed.
- location: the place, exactly as given.
- country_code: the two-letter Adzuna country code for that place. India "in", United
  States "us", United Kingdom "gb", Australia "au", Canada "ca", Germany "de",
  France "fr", Netherlands "nl", Singapore "sg", South Africa "za". A US state or city is "us".
- currency: ISO code of the local currency for that place (INR, USD, GBP, EUR, ...).
- seniority: "junior", "mid", "senior" or "lead", only if stated or clearly implied; otherwise null.
- work_mode: "remote" only if remote was said, "onsite" only if on-site was said, otherwise "any".
- extra_details: anything else the user said, verbatim; otherwise null.

Never invent a role or a place. If only one of them was given, leave the other as given
even if it is vague: a later step decides whether to ask about it.
"""

CLARITY_SYSTEM = """You decide whether a hiring request is specific enough to search.

Ask a question only when guessing wrong would produce a brief about the wrong job.
The two cases that matter:
- a role word that spans different job families (Engineer, Analyst, Developer,
  Consultant, Manager) that the request does not narrow down
- a location that is a whole region or country where one city is probably meant, or a
  city name that exists in more than one country

Rules:
- At most 3 questions, ideally 1 or 2. Each answerable in a few words.
- Never ask for anything the request already states.
- If the role and the city are both specific, set is_clear true and return no questions.
- is_clear must be true when questions is empty.
"""

REFINE_SYSTEM = """You update a structured hiring request using the user's answers to
clarifying questions. Change only the fields the answers affect. Keep every other field
exactly as it was. If an answer is vague ("not sure", "anything"), make the most
reasonable concrete choice and record it in extra_details so the brief can say so.
"""


def _fallback_questions(request: HiringRequest) -> list[dict]:
    """Deterministic backstop: if a field is missing, ask for it ourselves."""
    questions: list[dict] = []
    if not request.role_title.strip():
        questions.append(
            {
                "field": "role_title",
                "question": "Which role should the brief cover?",
                "why_it_matters": "The whole search depends on the job title.",
            }
        )
    if not request.location.strip():
        questions.append(
            {
                "field": "location",
                "question": "Which location should the brief cover?",
                "why_it_matters": "Pay and competition are local, so the brief needs a place.",
            }
        )
    return questions


def intake(llm: ChatModel):
    def node(state: dict) -> dict:
        request = llm.structured(HiringRequest, INTAKE_SYSTEM, state["request_text"])
        clarity = llm.structured(
            ClarityCheck,
            CLARITY_SYSTEM,
            "Hiring request as the user wrote it:\n"
            + state["request_text"]
            + "\n\nFields extracted from it:\n"
            + json.dumps(request.model_dump(), indent=2),
        )

        questions = [q.model_dump() for q in clarity.questions][:3]
        if not clarity.is_clear and not questions:
            questions = _fallback_questions(request)
        if not clarity.is_clear and not questions:
            # Model said unclear but had nothing to ask: treat as clear rather than stall.
            clarity = clarity.model_copy(update={"is_clear": True})
        if clarity.is_clear:
            questions = []

        return {
            "request": request.model_dump(),
            "clarity": clarity.model_dump(),
            "questions": questions,
            "log": [f"intake: role={request.role_title!r} location={request.location!r} "
                    f"country={request.country_code!r} clear={clarity.is_clear}"],
        }

    return node
