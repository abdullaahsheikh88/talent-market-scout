"""Step 4: batched extraction, then deterministic aggregation.

The model reads each posting and names the skills it actually asks for. It never
counts, averages or sums: that happens in stats.py, so two runs over the same postings
give the same numbers.
"""

from __future__ import annotations

import json

from langgraph.types import Send

from ..config import Settings
from ..llm import ChatModel, LLMError
from ..schemas import BatchExtraction, HiringRequest, Posting, SearchPlan
from ..stats import build_stats

SKILLS_SYSTEM = """You read job postings and list the concrete skills each one asks for.

Rules:
- Only what the posting names or clearly describes. No inference from the job title alone.
- Prefer the tool or technology as written: "PostgreSQL", "Power BI", "Excel", "dbt",
  "Stakeholder Management". Keep it to skills a hiring manager would put in a job description.
- Drop soft filler ("team player", "fast-paced"), benefits, and the company's own product name.
- One entry per distinct skill. Maximum 25 per posting.
- Return one object per posting, in the same order, with the same posting_id you were given.
- If a posting has no recognisable skills, return it with an empty list. Never skip it.
"""


def fan_out_batches(state: dict, settings: Settings):
    """One Send per batch, so batches run in parallel and merge on the reducer."""
    postings = state.get("postings") or []
    if not postings:
        return "aggregate"
    size = max(1, settings.batch_size)
    batches = [postings[index : index + size] for index in range(0, len(postings), size)]
    return [Send("extract_batch", {"batch": batch}) for batch in batches]


def extract_batch(llm: ChatModel):
    def node(state: dict) -> dict:
        batch = [Posting(**raw) for raw in state.get("batch", [])]
        if not batch:
            return {"batch_extractions": []}
        payload = [
            {"posting_id": p.id, "title": p.title, "company": p.company, "description": p.description}
            for p in batch
        ]
        try:
            extraction = llm.structured(BatchExtraction, SKILLS_SYSTEM, json.dumps(payload))
        except LLMError as exc:
            # One unreadable batch must not sink the run: the pay and volume numbers do
            # not depend on it, and the brief will say the skill analysis is incomplete.
            return {
                "batch_extractions": [],
                "model_errors": [f"skill extraction failed on a batch of {len(batch)} postings: {exc}"],
            }
        valid = {p.id for p in batch}
        cleaned = [item.model_dump() for item in extraction.postings if item.posting_id in valid]
        return {"batch_extractions": [{"postings": cleaned}]}

    return node


def aggregate(settings: Settings):
    def node(state: dict) -> dict:
        postings = [Posting(**raw) for raw in state.get("postings", [])]
        request = HiringRequest(**state["request"])
        plan = SearchPlan(**state["plan"])

        per_posting: dict[str, list[str]] = {}
        for extraction in state.get("batch_extractions", []):
            for item in extraction.get("postings", []):
                per_posting.setdefault(item["posting_id"], []).extend(item.get("skills", []))

        stats = build_stats(
            postings=postings,
            per_posting_skills=per_posting,
            plan=plan,
            requested_currency=request.currency,
        )
        return {
            "stats": stats.model_dump(),
            "log": [f"aggregate: {stats.relevant_postings} postings, "
                    f"{stats.salary.disclosed} with usable pay, "
                    f"{len(stats.skills)} distinct skills"],
        }

    return node
