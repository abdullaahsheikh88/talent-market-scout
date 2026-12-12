"""Step 5: the structured brief.

The model writes prose and judgement. It does not get to invent a number: it is handed
the computed stats, told those are the only numbers it may use, and its insights are
then checked against the confidence thresholds before the brief is finalised.

If the model cannot produce a valid brief at all, we do not crash and we do not ship an
empty page: `_fallback_body` builds one from the numbers alone, and the run notes say so.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from ..confidence import confidence_for, confidence_reason, reconcile_insights, suggested_outlook
from ..llm import ChatModel, LLMError
from ..render import render_brief, where_phrase
from ..schemas import (
    BriefBody,
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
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
MIN_DISCLOSED_FOR_BAND = 5


def _money(value: float | None, currency: str) -> str:
    return "n/a" if value is None else f"{currency} {value:,.0f}"


def _answers_as_lines(answers: dict) -> list[str]:
    lines: list[str] = []
    for key, value in answers.items():
        if isinstance(value, list):
            value = "; ".join(str(item) for item in value)
        lines.append(f"{key}: {value}")
    return lines


def _fallback_body(stats: MarketStats, request: HiringRequest, outlook: str, reason: str) -> BriefBody:
    """A brief built from the numbers alone, for when the model cannot write one."""
    salary = stats.salary
    currency = salary.currency
    insights: list[Insight] = [
        Insight(
            claim=f"{stats.relevant_postings} relevant postings appeared in the last {stats.window_days} days",
            confidence=confidence_for(stats.relevant_postings),
            evidence_count=stats.relevant_postings,
            basis=confidence_reason(stats.relevant_postings, confidence_for(stats.relevant_postings)),
        )
    ]
    if salary.median is not None:
        insights.append(
            Insight(
                claim=(
                    f"Stated pay runs from {_money(salary.p25, currency)} to {_money(salary.p75, currency)} "
                    f"a year, with a median of {_money(salary.median, currency)}"
                ),
                confidence=confidence_for(salary.disclosed),
                evidence_count=salary.disclosed,
                basis=f"{salary.disclosed} of {salary.total} postings stated pay",
            )
        )
    insights.append(
        Insight(
            claim=f"{salary.disclosure_share:.0%} of postings state a salary at all",
            confidence=confidence_for(stats.relevant_postings),
            evidence_count=stats.relevant_postings,
            basis="counted across the whole sample; estimated pay is not counted as stated",
        )
    )
    if stats.top_employers:
        top = stats.top_employers[0]
        insights.append(
            Insight(
                claim=f"{top.company} is the most frequent employer, with {top.count} postings",
                confidence=confidence_for(top.count),
                evidence_count=top.count,
                basis=f"{top.count} postings carry that employer's name",
            )
        )
    if stats.skills:
        top = stats.skills[:3]
        insights.append(
            Insight(
                claim="The most requested skills are "
                + ", ".join(f"{item.skill} ({item.count} postings)" for item in top),
                confidence=confidence_for(top[0].count),
                evidence_count=top[0].count,
                basis="counted once per posting, spelling variants merged",
            )
        )

    band = (
        f"{_money(salary.p25, currency)} to {_money(salary.p75, currency)} per year, "
        f"median {_money(salary.median, currency)}"
        if salary.median is not None
        else "no usable pay data in this sample; ask candidates for their expectation"
    )
    summary = (
        f"{stats.relevant_postings} postings for {request.role_title} {where_phrase(request.location)} were "
        f"collected over the last {stats.window_days} days, from {len(stats.top_employers)} named "
        f"employers. {salary.disclosed} of them state pay. The market reads as {outlook.lower()} "
        f"on the evidence available."
    )
    return BriefBody(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=request.role_title,
            salary_band=band,
            top_skills=[item.skill for item in stats.skills[:5]],
        ),
        hiring_outlook=outlook,
        outlook_reason=reason,
    )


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

        model_errors: list[str] = []
        try:
            body = llm.structured(BriefBody, BRIEF_SYSTEM, prompt)
        except LLMError as exc:
            body = _fallback_body(stats, request, outlook, outlook_reason)
            model_errors.append(
                f"the model could not write the brief ({exc}); this one was built from the numbers alone"
            )

        insights, warnings = reconcile_insights(body.insights, stats)
        if not insights:
            warnings.append("the model returned no insights; the brief has none")
        if body.hiring_outlook != outlook:
            warnings.append(
                f"outlook '{body.hiring_outlook}' differs from the rule's '{outlook}' "
                f"({outlook_reason}); the model's reason was kept"
            )
        if stats.salary.disclosed < MIN_DISCLOSED_FOR_BAND:
            warnings.append(
                f"only {stats.salary.disclosed} of {stats.salary.total} postings state pay, "
                f"below the {MIN_DISCLOSED_FOR_BAND} needed for a salary band to mean much"
            )
        warnings.extend(model_errors)
        warnings.extend(state.get("model_errors", []))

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
