"""Turning a list of real postings into the numbers the brief is allowed to quote."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from .salary import COUNTRY_CURRENCY, salary_stats
from .schemas import EmployerCount, MarketStats, Posting, SearchPlan, SkillStat
from .skills import skill_counts

TOP_EMPLOYERS = 5
TOP_SKILLS = 15
KEYLESS_BOARDS = {"remoteok", "remotive", "jobicy", "arbeitnow", "workingnomads"}


def choose_currency(postings: list[Posting], requested: str) -> tuple[str, str | None]:
    """Report one currency. Prefer the requested one; fall back to the dominant one."""
    counts = Counter(p.salary_currency for p in postings if p.salary_currency)
    if not counts:
        return requested.upper(), None
    if counts.get(requested.upper()):
        return requested.upper(), None
    dominant, _ = counts.most_common(1)[0]
    return dominant, (
        f"Requested {requested.upper()} but {counts[dominant]} of {sum(counts.values())} "
        f"postings disclose {dominant}, so the brief reports {dominant}"
    )


def _age_days(posted: str | None, now: datetime) -> float | None:
    if not posted:
        return None
    text = posted.replace("Z", "+00:00")
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (now - when).total_seconds() / 86400)


def build_stats(
    postings: list[Posting],
    per_posting_skills: dict[str, list[str]],
    plan: SearchPlan,
    requested_currency: str,
    now: datetime | None = None,
) -> MarketStats:
    now = now or datetime.now(timezone.utc)
    currency, currency_note = choose_currency(postings, requested_currency)

    ages = [age for age in (_age_days(p.posted_date, now) for p in postings) if age is not None]
    dated = [(age, p.posted_date) for p in postings if (age := _age_days(p.posted_date, now)) is not None]
    newest = min(dated)[1] if dated else None

    employers = Counter(p.company for p in postings if p.company and p.company != "Unknown")
    top_employers = [EmployerCount(company=name, count=count) for name, count in employers.most_common(TOP_EMPLOYERS)]

    salary = salary_stats(postings, currency)
    skills: list[SkillStat] = skill_counts(per_posting_skills, len(postings))[:TOP_SKILLS]

    adzuna_used = any(p.source.startswith("adzuna") for p in postings)
    keyless_used = any(p.source in KEYLESS_BOARDS for p in postings)
    assumptions = [
        "Salary figures are annualised: hourly rates at 2,080 hours a year, daily rates at 260 days.",
        "We never convert between currencies: the brief reports one currency and counts what it excluded.",
        "Skills are counted once per posting, after merging spelling variants such as Postgres and PostgreSQL.",
        "Only postings returned by the jobs API are counted; nothing is scraped from sites that forbid it.",
    ]
    if salary.excluded_predicted:
        assumptions.append(
            f"Pay disclosure counts only pay the employer stated. The API had estimated pay for "
            f"{salary.excluded_predicted} postings and those are excluded from the disclosure share."
        )
    if adzuna_used:
        assumptions.append(
            "Adzuna sends no currency and no period, so its pay is read as annual in the country's local currency."
        )
    if keyless_used:
        assumptions.append(
            "The keyless boards (Remote OK, Remotive, Jobicy, Arbeitnow, Working Nomads) are remote-work "
            "boards and state pay far less often; a posting that states none counts as undisclosed rather "
            "than being estimated."
        )
    if currency_note:
        assumptions.append(currency_note)
    if not ages:
        assumptions.append("No usable posting dates were returned, so recency could not be computed.")

    return MarketStats(
        total_postings=len(postings),
        relevant_postings=len(postings),
        window_days=plan.date_window_days,
        newest_posting=newest,
        median_age_days=round(sorted(ages)[len(ages) // 2], 1) if ages else None,
        top_employers=top_employers,
        salary=salary,
        skills=skills,
        assumptions=assumptions,
    )


def country_currency(country_code: str) -> str:
    return COUNTRY_CURRENCY.get(country_code.lower(), "USD")
