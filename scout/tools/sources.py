"""Job board adapters.

Adzuna is the one this project was designed around: it takes a city and a country, and it
returns structured pay. It needs a free API key.

The five others need no key at all. They are remote-work boards, so they answer "what does
this role pay in the remote market" rather than "what does it pay in Bangalore", and they
return only their latest listings with no server-side search. So for those we fetch the
latest page and match the role words here, in Python, against the title and the tags.
Matching the title is deliberately strict: a "data analyst" search must not return a
detection engineer because the word "data" appears in the description.

That is the honest trade: no key, no city-level coverage, and a smaller sample than a
paid board would give. Each adapter returns the same `Posting` shape, so the graph does
not know or care which board a posting came from. The board is kept on `Posting.source`
and in the evidence file.

Attribution: postings keep their original `url`, and the README names each board.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import requests

from ..schemas import Posting

REMOTE_OK_URL = "https://remoteok.com/api"
REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs"
ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"
WORKING_NOMADS_URL = "https://www.workingnomads.com/api/exposed_jobs/"

USER_AGENT = "talent-market-scout/0.1 (+https://github.com/abdullaahsheikh88)"
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_DESCRIPTION_CHARS = 1200
WORLDWIDE = {"", "worldwide", "anywhere", "any", "global", "remote", "world wide", "any location"}
ROLE_STOPWORDS = {"senior", "junior", "lead", "sr", "jr", "staff", "principal", "intern", "remote", "hybrid"}


@dataclass
class SourceResult:
    source: str
    ok: bool
    postings: list[Posting] = field(default_factory=list)
    total_available: int = 0
    error: str | None = None


def _get_json(url: str, params: dict | None, timeout: float) -> tuple[Any | None, str | None]:
    """GET with two retries on throttling and server errors. Never raises."""
    last_error = ""
    for attempt in range(3):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            )
            if response.status_code == 200:
                return response.json(), None
            if response.status_code in RETRY_STATUSES:
                last_error = f"HTTP {response.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            return None, f"HTTP {response.status_code}: {response.text[:160]}"
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return None, f"unavailable after 3 attempts ({last_error})"


def _strip_html(text: str | None, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    if not text:
        return ""
    plain = re.sub(r"<[^>]+>", " ", str(text))
    plain = re.sub(r"&[a-z]+;", " ", plain)
    return " ".join(plain.split())[:limit]


def role_tokens(what: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9+#.]+", (what or "").lower())
    return [token for token in tokens if token not in ROLE_STOPWORDS and len(token) > 1]


def is_relevant(title: str, tags: str, what: str) -> bool:
    """Every role word must appear in the job title.

    Title only, not the description and not the tags. Being strict here is what keeps a
    "data analyst" search from filling up with detection engineers, sales analysts and
    account executives. It costs recall, and the agent's broadening step is what recovers
    volume when the sample comes back thin.
    """
    tokens = role_tokens(what)
    if not tokens:
        return True
    head = (title or "").lower()
    return all(token in head for token in tokens)


def location_ok(location: str | None, where: str) -> bool:
    """No place asked, or a remote/anywhere request, accepts everything.

    A named place also accepts worldwide-remote postings, because those are open to it.
    """
    if not where:
        return True
    asked = where.strip().lower()
    if asked in WORLDWIDE:
        return True
    text = (location or "").strip().lower()
    if text in WORLDWIDE:
        return True
    return asked in text


def parse_salary_text(text: str | None) -> tuple[float, float, str, str] | None:
    """Parse the free-text salary some boards send, e.g. "$120k - $150k" or "£60,000".

    Conservative on purpose: anything it cannot read confidently returns None, which the
    brief reports as undisclosed rather than as a guessed number.
    """
    if not text:
        return None
    cleaned = text.replace(",", "").strip()
    currency = "USD"
    for symbol, code in (("$", "USD"), ("£", "GBP"), ("€", "EUR"), ("₹", "INR")):
        if symbol in cleaned:
            currency = code
            break

    numbers = re.findall(r"(\d+(?:\.\d+)?)\s*([km])?", cleaned, flags=re.I)
    values: list[float] = []
    for number, suffix in numbers:
        value = float(number)
        if suffix:
            value *= 1000 if suffix.lower() == "k" else 1_000_000
        values.append(value)

    period = "hour" if re.search(r"/\s*(hr|hour)|per hour|hourly", cleaned, re.I) else "year"
    floor = 1 if period == "hour" else 1000  # an hourly rate is small, an annual one is not
    values = [value for value in values if value >= floor]
    if not values:
        return None
    low, high = min(values), max(values)
    if period == "hour" and high > 500:  # an "hourly" rate that high is really annual
        period = "year"
    return low, high, currency, period


def _epoch_to_iso(value: Any) -> str | None:
    if not isinstance(value, (int, float)):
        return None
    return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()


def fetch_remoteok(what: str, where: str, limit: int, timeout: float) -> SourceResult:
    payload, error = _get_json(REMOTE_OK_URL, None, timeout)
    if error:
        return SourceResult("remoteok", False, error=error)
    rows = [row for row in (payload or []) if isinstance(row, dict) and row.get("id")]
    postings: list[Posting] = []
    for row in rows:
        title = (row.get("position") or "").strip()
        tags = " ".join(row.get("tags") or [])
        if not is_relevant(title, tags, what):
            continue
        location = (row.get("location") or "Remote").strip() or "Remote"
        if not location_ok(location, where):
            continue
        low, high = row.get("salary_min") or None, row.get("salary_max") or None
        postings.append(
            Posting(
                id=f"remoteok:{row['id']}",
                title=title or "Untitled role",
                company=(row.get("company") or "Unknown").strip(),
                location=location,
                description=_strip_html(row.get("description")),
                salary_min=float(low) if low else None,
                salary_max=float(high) if high else None,
                salary_currency="USD" if (low or high) else None,
                salary_period="year" if (low or high) else None,
                posted_date=row.get("date"),
                url=row.get("url"),
                source="remoteok",
            )
        )
        if len(postings) >= limit:
            break
    return SourceResult("remoteok", True, postings, total_available=len(rows))


def fetch_remotive(what: str, where: str, limit: int, timeout: float) -> SourceResult:
    payload, error = _get_json(REMOTIVE_URL, {"search": what, "limit": 50}, timeout)
    if error:
        return SourceResult("remotive", False, error=error)
    rows = (payload or {}).get("jobs") or []
    postings: list[Posting] = []
    for row in rows:
        title = (row.get("title") or "").strip()
        tags = " ".join(row.get("tags") or [])
        if not is_relevant(title, tags, what):
            continue
        location = (row.get("candidate_required_location") or "Remote").strip() or "Remote"
        if not location_ok(location, where):
            continue
        parsed = parse_salary_text(row.get("salary"))
        postings.append(
            Posting(
                id=f"remotive:{row.get('id')}",
                title=title or "Untitled role",
                company=(row.get("company_name") or "Unknown").strip(),
                location=location,
                description=_strip_html(row.get("description")),
                salary_min=parsed[0] if parsed else None,
                salary_max=parsed[1] if parsed else None,
                salary_currency=parsed[2] if parsed else None,
                salary_period=parsed[3] if parsed else None,  # type: ignore[arg-type]
                posted_date=row.get("publication_date"),
                url=row.get("url"),
                source="remotive",
            )
        )
        if len(postings) >= limit:
            break
    return SourceResult("remotive", True, postings, total_available=len(rows))


def fetch_jobicy(what: str, where: str, limit: int, timeout: float) -> SourceResult:
    # Jobicy's tag and industry parameters do not narrow the feed, so we filter here.
    payload, error = _get_json(JOBICY_URL, {"count": 50}, timeout)
    if error:
        return SourceResult("jobicy", False, error=error)
    rows = (payload or {}).get("jobs") or []
    postings: list[Posting] = []
    for row in rows:
        title = (row.get("jobTitle") or "").strip()
        industries = " ".join(row.get("jobIndustry") or [])
        if not is_relevant(title, industries, what):
            continue
        location = (row.get("jobGeo") or "Remote").strip() or "Remote"
        if not location_ok(location, where):
            continue
        low, high = row.get("annualSalaryMin"), row.get("annualSalaryMax")
        postings.append(
            Posting(
                id=f"jobicy:{row.get('id')}",
                title=title or "Untitled role",
                company=(row.get("companyName") or "Unknown").strip(),
                location=location,
                description=_strip_html(row.get("jobDescription") or row.get("jobExcerpt")),
                salary_min=float(low) if low else None,
                salary_max=float(high) if high else None,
                salary_currency=row.get("salaryCurrency") or ("USD" if (low or high) else None),
                salary_period="year" if (low or high) else None,
                posted_date=row.get("pubDate"),
                url=row.get("url"),
                source="jobicy",
            )
        )
        if len(postings) >= limit:
            break
    return SourceResult("jobicy", True, postings, total_available=len(rows))


def fetch_arbeitnow(what: str, where: str, limit: int, timeout: float) -> SourceResult:
    payload, error = _get_json(ARBEITNOW_URL, None, timeout)
    if error:
        return SourceResult("arbeitnow", False, error=error)
    rows = (payload or {}).get("data") or []
    postings: list[Posting] = []
    for row in rows:
        title = (row.get("title") or "").strip()
        tags = " ".join(row.get("tags") or [])
        if not is_relevant(title, tags, what):
            continue
        location = "Remote" if row.get("remote") else (row.get("location") or "").strip()
        if not location_ok(location, where):
            continue
        postings.append(
            Posting(
                id=f"arbeitnow:{row.get('slug')}",
                title=title or "Untitled role",
                company=(row.get("company_name") or "Unknown").strip(),
                location=location or "Unknown",
                description=_strip_html(row.get("description")),
                posted_date=_epoch_to_iso(row.get("created_at")),
                url=row.get("url"),
                source="arbeitnow",
            )
        )
        if len(postings) >= limit:
            break
    return SourceResult("arbeitnow", True, postings, total_available=len(rows))


def fetch_workingnomads(what: str, where: str, limit: int, timeout: float) -> SourceResult:
    payload, error = _get_json(WORKING_NOMADS_URL, None, timeout)
    if error:
        return SourceResult("workingnomads", False, error=error)
    rows = payload if isinstance(payload, list) else []
    postings: list[Posting] = []
    for row in rows:
        title = (row.get("title") or "").strip()
        tags = row.get("tags") or ""
        if isinstance(tags, list):
            tags = " ".join(tags)
        if not is_relevant(title, str(tags), what):
            continue
        location = (row.get("location") or "Remote").strip() or "Remote"
        if not location_ok(location, where):
            continue
        url = row.get("url") or ""
        postings.append(
            Posting(
                id=f"workingnomads:{url.rstrip('/').rsplit('/', 1)[-1] or title[:40]}",
                title=title or "Untitled role",
                company=(row.get("company_name") or "Unknown").strip(),
                location=location,
                description=_strip_html(row.get("description")),
                posted_date=row.get("pub_date"),
                url=url or None,
                source="workingnomads",
            )
        )
        if len(postings) >= limit:
            break
    return SourceResult("workingnomads", True, postings, total_available=len(rows))


KEYLESS_ADAPTERS: dict[str, Callable[..., SourceResult]] = {
    "remoteok": fetch_remoteok,
    "remotive": fetch_remotive,
    "jobicy": fetch_jobicy,
    "arbeitnow": fetch_arbeitnow,
    "workingnomads": fetch_workingnomads,
}


def search_keyless(
    what: str,
    where: str,
    limit: int,
    timeout: float,
    sources: list[str] | None = None,
) -> tuple[list[Posting], list[str], int]:
    """Query every keyless board and merge. Returns (postings, errors, total available)."""
    postings: list[Posting] = []
    errors: list[str] = []
    total = 0
    for name in sources or list(KEYLESS_ADAPTERS):
        adapter = KEYLESS_ADAPTERS.get(name)
        if adapter is None:
            continue
        result = adapter(what, where, limit, timeout)
        if not result.ok:
            errors.append(f"{name}: {result.error}")
            continue
        total += result.total_available
        postings.extend(result.postings)
    return postings, errors, total
