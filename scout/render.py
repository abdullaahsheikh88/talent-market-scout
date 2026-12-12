"""Markdown for the brief.

Rendered from the Pydantic object, not written by the model, so the JSON and the
Markdown can never disagree.
"""

from __future__ import annotations

from .schemas import MarketBrief

CONFIDENCE_MARK = {"High": "**High**", "Medium": "Medium", "Low": "_Low_"}
REMOTE_WORDS = {"remote", "worldwide", "anywhere", "any", "global", "any location"}


def where_phrase(location: str) -> str:
    """A place reads "in Bangalore"; a remote market reads "(remote)"."""
    cleaned = (location or "").strip()
    if cleaned.lower() in REMOTE_WORDS:
        return "(remote)"
    return f"in {cleaned}" if cleaned else ""
OUTLOOK_LINE = {
    "Favourable": "Favourable",
    "Competitive": "Competitive",
    "Hard to fill": "Hard to fill",
}


def _money(value: float | None, currency: str) -> str:
    if value is None:
        return "n/a"
    return f"{currency} {value:,.0f}"


def render_brief(brief: MarketBrief) -> str:
    notes = brief.run_notes
    lines: list[str] = []
    lines.append(f"# Talent market brief: {brief.role} {where_phrase(brief.location)}")
    lines.append("")
    lines.append(f"_Generated {brief.generated_at} from {notes.postings_analysed} live postings._")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")
    lines.append("## Insights")
    for insight in brief.insights:
        lines.append(
            f"- {insight.claim} ({CONFIDENCE_MARK.get(insight.confidence, insight.confidence)}, "
            f"{insight.evidence_count} postings. {insight.basis})"
        )
    lines.append("")
    lines.append("## Recommendations")
    lines.append(f"- **Job title:** {brief.recommendations.job_title}")
    lines.append(f"- **Salary band:** {brief.recommendations.salary_band}")
    lines.append(f"- **Lead the job description with:** {', '.join(brief.recommendations.top_skills)}")
    lines.append("")
    lines.append("## Hiring outlook")
    lines.append(
        f"**{OUTLOOK_LINE.get(brief.hiring_outlook, brief.hiring_outlook)}**. {brief.outlook_reason}"
    )
    lines.append("")
    lines.append("## Run notes")
    if notes.questions_asked:
        lines.append("Questions the agent asked:")
        for question, answer in zip(notes.questions_asked, notes.answers_given + [""] * len(notes.questions_asked)):
            lines.append(f"- {question} -> {answer}")
    else:
        lines.append("- No clarifying questions were needed.")
    lines.append(f"- Postings fetched: {notes.postings_fetched}, analysed: {notes.postings_analysed}")
    lines.append(f"- Search attempts: {notes.search_attempts}" + (" (broadened)" if notes.broadened else ""))
    if notes.api_errors:
        lines.append(f"- API problems: {'; '.join(notes.api_errors)}")
    if notes.assumptions:
        lines.append("- Assumptions:")
        for assumption in notes.assumptions:
            lines.append(f"  - {assumption}")
    if notes.warnings:
        lines.append("- Checks that fired while writing the brief:")
        for warning in notes.warnings:
            lines.append(f"  - {warning}")
    lines.append("")
    return "\n".join(lines)
