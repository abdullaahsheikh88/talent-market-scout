"""Step 3a: turn the request into a search plan, with an optional approval pause."""

from __future__ import annotations

import json

from langgraph.types import interrupt

from ..config import Settings
from ..llm import ChatModel
from ..schemas import HiringRequest, SearchPlan

PLAN_SYSTEM = """You draft a search plan for a jobs API.

- title_variants: 3 to 5 search phrases that would find this role, ordered from most to
  least specific. Include the user's own wording first. Use the vocabulary employers use
  in job ads, not the user's phrasing if it is unusual.
- location: the place to filter by, as a plain place name ("Bangalore", "New York").
- country_code: the Adzuna country code.
- date_window_days: how far back to search. 30 is the default; use 14 for roles that turn
  over fast, 60 only for senior or niche roles.
- rationale: one sentence on why these variants.

Do not add a variant that means a different job.
"""


def make_plan(llm: ChatModel, settings: Settings):
    def node(state: dict) -> dict:
        request = HiringRequest(**state["request"])
        plan = llm.structured(
            SearchPlan,
            PLAN_SYSTEM,
            "Hiring request:\n" + json.dumps(request.model_dump(), indent=2),
        )
        plan = plan.model_copy(
            update={
                "target_postings": settings.target_postings,
                "country_code": plan.country_code or request.country_code,
                "attempts": 0,
            }
        )
        update = {"plan": plan.model_dump(), "log": [f"plan: {plan.title_variants} in {plan.location!r}"]}
        if settings.plan_approval:
            update["plan_approved"] = False
        return update

    return node


def approve_plan(state: dict) -> dict:
    """Second, optional pause: the user can edit the plan before we spend API calls."""
    plan = state["plan"]
    decision = interrupt(
        {
            "kind": "plan_approval",
            "plan": plan,
            "instruction": "Approve the plan, or send back an edited one, and the fetch resumes.",
        }
    )
    if isinstance(decision, dict) and decision.get("plan"):
        edited = SearchPlan(**{**plan, **decision["plan"]})
        return {"plan": edited.model_dump(), "plan_approved": True,
                "log": ["plan: approved after user edits"]}
    return {"plan_approved": True, "log": ["plan: approved as drafted"]}
