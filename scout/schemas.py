"""Every object that crosses a boundary in the graph.

Two rules keep this file honest:
  * Anything the LLM produces is a Pydantic model (structured output, no free-text parsing).
  * Numbers that end up in the brief are computed in Python from real postings, never
    written by the model. The model only narrates numbers it was handed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Period = Literal["year", "month", "week", "day", "hour"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    """The hiring request, normalised. This is what the rest of the graph reads."""

    role_title: str = Field(description="Job title as given, e.g. 'Data Analyst'")
    location: str = Field(description="Location as given, e.g. 'Bangalore' or 'Texas'")
    country_code: str = Field(
        default="us",
        description="Two-letter Adzuna country code: us, gb, in, au, ca, de, fr, nl, sg, za, ...",
    )
    seniority: str | None = Field(
        default=None, description="junior / mid / senior / lead, if the user said or implied it"
    )
    work_mode: WorkMode = "any"
    currency: str = Field(default="USD", description="ISO 4217 code the brief should report in")
    extra_details: str | None = None


class ClarityQuestion(BaseModel):
    field: str = Field(description="State field the question resolves, e.g. 'role_title'")
    question: str = Field(description="One short question, in the user's language")
    why_it_matters: str = Field(description="What changes in the search once answered")


class ClarityCheck(BaseModel):
    is_clear: bool = Field(
        description="True only if role and location are specific enough to search without guessing"
    )
    ambiguous_fields: list[str] = Field(default_factory=list)
    questions: list[ClarityQuestion] = Field(
        default_factory=list, description="1 to 3 questions. Empty when is_clear is true."
    )


class SearchPlan(BaseModel):
    """Deterministic plan the fetch node works from. Broadening mutates it in code."""

    title_variants: list[str]
    location: str
    country_code: str
    date_window_days: int = 30
    target_postings: int = 40
    rationale: str = ""
    attempts: int = 0


class Posting(BaseModel):
    """One real posting, as returned by the jobs API."""

    id: str
    title: str
    company: str
    location: str
    description: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: Period | None = None
    salary_predicted: bool = Field(
        default=False,
        description="True when the API estimated the pay instead of the employer stating it",
    )
    posted_date: str | None = None
    url: str | None = None
    source: str = "adzuna"


class PostingSkills(BaseModel):
    """Skills the model found in one posting."""

    posting_id: str
    skills: list[str] = Field(
        default_factory=list, description="Concrete skills/tools named in the posting text"
    )


class BatchExtraction(BaseModel):
    postings: list[PostingSkills] = Field(default_factory=list)


class SkillStat(BaseModel):
    skill: str
    count: int
    share: float = Field(description="count / relevant postings, 0-1")


class EmployerCount(BaseModel):
    company: str
    count: int


class SalaryStats(BaseModel):
    currency: str
    period: Period = "year"
    disclosed: int
    total: int
    disclosure_share: float
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    excluded_other_currency: int = 0
    excluded_unparsed: int = 0
    excluded_predicted: int = 0


class MarketStats(BaseModel):
    """Everything numeric in the brief comes from here. Computed in Python."""

    total_postings: int
    relevant_postings: int
    window_days: int
    newest_posting: str | None = None
    median_age_days: float | None = None
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary: SalaryStats
    skills: list[SkillStat] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    claim: str = Field(description="One finding, specific and checkable")
    confidence: Confidence
    evidence_count: int = Field(description="How many postings back this claim")
    basis: str = Field(description="Why that confidence level, in one clause")


class Recommendations(BaseModel):
    job_title: str
    salary_band: str = Field(description="e.g. 'INR 900,000 - 1,400,000 per year'")
    top_skills: list[str] = Field(default_factory=list, description="3-5 skills to lead the JD with")


class BriefBody(BaseModel):
    """The model's half of the brief. Run notes are added in code, not generated."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line explaining the outlook")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    search_attempts: int = 0
    broadened: bool = False
    api_errors: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    run_notes: RunNotes
