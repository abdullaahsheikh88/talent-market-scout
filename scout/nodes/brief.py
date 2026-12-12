"""Step 5: the structured brief.

The model writes prose and judgement. It does not get to invent a number: it is handed
the computed stats, told those are the only numbers it may use, and its insights are
then checked against the confidence thresholds before the brief is finalised.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from ..confidence import reconcile_insights, suggested_outlook
from ..llm import ChatModel
from ..render import render_brief
from ..schemas import (
    BriefBody,
    HiringRequest,
    MarketBrief,
    MarketStats,
    RunNotes,
    SearchPlan,
)

BRIEF_SYSTEM = """You write a talent market brief that a customer success manager hands to a client.

You are given STATS: numbers computed from real job postings. They are the only numbers
you may use. You are given SUGGESTED_OUTLOOK: a rule of thumb derived from those numbers.

Rules:
- Every insight must be checkable against STATS. No outside knowledge, no estimates, no
  "typically" or "in general" claims.
- evidence_count is the number of postings behind that claim and may not exceed the
  postings in STATS. If a claim rests on part of the sample, say which part.
- summary: 2 to 3 sentences on the market for this role in this place. No recommendations yet.
- insights: 3 to 6 findings. Cover volume and recency, pay, pay disclosure, employers, and
  skills. One insight may be about what the data cannot show.
- Disclosed pay means the employer stated it. Estimated pay is excluded from that count, so
  do not describe an estimate as disclosed.
- recommendations.job_title: the title to advertise, chosen from the titles that actually
  appear in the postings.
- recommendations.salary_band: state the p25 to p75 range with the median, in the STATS
  currency and per year. If STATS has no usable pay, say so and recommend asking for
  disclosed ranges instead.
- recommendations.top_skills: 3 to 5 skills, taken from the top of the STATS skill list.
- hiring_outlook: exactly one of Favourable, Competitive, Hard to fill. Use
  SUGGESTED_OUTLOOK unless STATS clearly contradicts it. If you disagree, say why.
- outlook_reason: one line.
- Plain business English. No hedging, no filler, no mention of the model or the prompt.
"""

SAMPLE_TITLES = 8


def _answers_as_lines(answers: dict) -> list[str]:
    lines: list[str] = []
    for key, value in answers.items():
        if isinstance(value, list):
            value = "; ".join(str(item) for item in value)
        lines.append(f"{key}: {value}")
    return lines


def write_brief(llm: ChatModel):
    def node(state: dict) -> dict:
        stats = MarketStats(**state["stats"])
        request = HiringRequest(**state["request"])
        plan = SearchPlan(**state["plan"])
        outlook, outlook_reason = suggested_outlook(stats)
        postings = state.get("postings", [])

        prompt = json.dumps(
            {
                "request": request.model_dump(),
                "search_plan": plan.model_dump(),
                "STATS": stats.model_dump(),
                "SUGGESTED_OUTLOOK": {"outlook": outlook, "reason": outlook_reason},
                "sample_titles_from_postings": [p["title"] for p in postings[:SAMPLE_TITLES]],
                "questions_asked": [q.get("question") for q in state.get("questions", [])],
                "answers_given": state.get("answers", {}),
            },
            indent=2,
        )
        body = llm.structured(BriefBody, BRIEF_SYSTEM, prompt)

        insights, warnings = reconcile_insights(body.insights, stats)
        if not insights:
            warnings.append("the model returned no insights; the brief has none")
        if body.hiring_outlook != outlook:
            warnings.append(
                f"outlook '{body.hiring_outlook}' differs from the rule's '{outlook}' "
                f"({outlook_reason}); the model's reason was kept"
            )

        notes = RunNotes(
            questions_asked=[q.get("question", "") for q in state.get("questions", [])],
            answers_given=_answers_as_lines(state.get("answers", {})),
            postings_fetched=len(postings),
            postings_analysed=stats.relevant_postings,
            search_attempts=plan.attempts + 1,
            broadened=plan.attempts > 0,
            api_errors=sorted(set(state.get("api_errors", []))),
            assumptions=stats.assumptions,
            warnings=warnings,
        )

        brief = MarketBrief(
            role=request.role_title,
            location=request.location,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            summary=body.summary,
            insights=insights,
            recommendations=body.recommendations,
            hiring_outlook=body.hiring_outlook,
            outlook_reason=body.outlook_reason,
            run_notes=notes,
        )
        return {
            "brief": brief.model_dump(),
            "brief_markdown": render_brief(brief),
            "log": [f"brief: {len(insights)} insights, outlook={brief.hiring_outlook}, "
                    f"{len(warnings)} warning(s)"],
        }

    return node
