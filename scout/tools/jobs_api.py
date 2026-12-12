"""The jobs API, exposed to the model as a LangChain tool.

The model decides what to search for; this module owns everything the model should not
have to think about: which source is configured, auth, retries, backoff, caching and
normalising a vendor payload into our own `Posting` shape.

Two families of source:

* Adzuna, which takes a city and a country and returns structured pay. Needs a free key.
* Remote OK, Remotive and Jobicy, which need no key but are remote-work boards: they
  return their latest listings and we filter them locally. See `sources.py`.

The choice is configuration (`SCOUT_JOBS_SOURCE`), not a model decision, because a model
that picks a source will pick the wrong one on a bad day and nothing in the brief would
say so.
"""

from __future__ import annotations

import time
from typing import Any

import requests
from langchain_core.tools import BaseTool, tool

from ..config import Settings
from ..salary import COUNTRY_CURRENCY
from ..schemas import Posting
from ..storage import Store
from .sources import search_keyless

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
MAX_DESCRIPTION_CHARS = 1200
RETRY_STATUSES = {429, 500, 502, 503, 504}
KEYLESS_SOURCES = ("remoteok", "remotive", "jobicy", "arbeitnow", "workingnomads")


class JobsAPIError(RuntimeError):
    pass


def _clean(text: str | None, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    if not text:
        return ""
    plain = " ".join(str(text).split())
    return plain[:limit]


def _normalise(raw: dict, country: str) -> Posting | None:
    posting_id = str(raw.get("id") or "").strip()
    title = _clean(raw.get("title"), 200)
    if not posting_id or not title:
        return None
    company = _clean((raw.get("company") or {}).get("display_name"), 200) or "Unknown"
    location = _clean((raw.get("location") or {}).get("display_name"), 200) or "Unknown"
    salary_min = raw.get("salary_min")
    salary_max = raw.get("salary_max")
    return Posting(
        id=posting_id,
        title=title,
        company=company,
        location=location,
        description=_clean(raw.get("description")),
        salary_min=float(salary_min) if isinstance(salary_min, (int, float)) else None,
        salary_max=float(salary_max) if isinstance(salary_max, (int, float)) else None,
        # Adzuna sends no currency and no period, so we state the assumption once rather
        # than guessing per row. salary_is_predicted tells us when the pay is an estimate.
        salary_currency=COUNTRY_CURRENCY.get(country.lower()),
        salary_period="year",
        salary_predicted=str(raw.get("salary_is_predicted") or "0").strip() in {"1", "true", "True"},
        posted_date=_clean(raw.get("created"), 40) or None,
        url=_clean(raw.get("redirect_url"), 500) or None,
        source=f"adzuna:{country}",
    )


def adzuna_search(
    settings: Settings,
    store: Store,
    what: str,
    where: str = "",
    country: str | None = None,
    results_per_page: int = 50,
    max_days_old: int = 30,
    page: int = 1,
) -> dict[str, Any]:
    """One Adzuna query with retries, backoff and a cache. Returns a dict, never raises."""
    country_code = (country or settings.default_country).lower()
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": max(1, min(results_per_page, 50)),
        "what": what,
        "max_days_old": max(1, min(max_days_old, 365)),
        "sort_by": "date",
        "content-type": "application/json",
    }
    if where:
        params["where"] = where

    key = Store.cache_key(
        kind="adzuna",
        country=country_code,
        params={k: v for k, v in params.items() if k not in ("app_id", "app_key")},
    )
    cached = store.get_cached(key)
    if cached is not None:
        return {**cached, "cached": True}

    url = f"{ADZUNA_BASE}/{country_code}/search/{max(1, page)}"
    last_error = ""
    payload: dict | None = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=settings.request_timeout)
            if response.status_code == 200:
                payload = response.json()
                break
            if response.status_code in RETRY_STATUSES:
                last_error = f"HTTP {response.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            return {
                "ok": False,
                "error": f"HTTP {response.status_code}: {response.text[:200]}",
                "postings": [],
                "total_available": 0,
            }
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))

    if payload is None:
        return {
            "ok": False,
            "error": f"jobs API unavailable after 3 attempts ({last_error})",
            "postings": [],
            "total_available": 0,
        }

    raw_results = payload.get("results") or []
    postings = [p for p in (_normalise(item, country_code) for item in raw_results) if p]
    result = {
        "ok": True,
        "total_available": int(payload.get("count") or 0),
        "returned": len(postings),
        "source": f"adzuna:{country_code}",
        "query": {"what": what, "where": where, "max_days_old": params["max_days_old"]},
        "postings": [p.model_dump() for p in postings],
    }
    store.put_cached(key, result)
    return result


def keyless_search(
    settings: Settings,
    store: Store,
    what: str,
    where: str,
    sources: list[str] | None,
    limit: int,
) -> dict[str, Any]:
    """Merge the keyless boards. Cached, because these feeds barely move between runs."""
    chosen = sources or list(KEYLESS_SOURCES)
    key = Store.cache_key(kind="keyless", what=what, where=where, sources=chosen)
    cached = store.get_cached(key)
    if cached is not None:
        return {**cached, "cached": True}

    postings, errors, total = search_keyless(
        what=what,
        where=where,
        limit=limit,
        timeout=settings.request_timeout,
        sources=chosen,
    )
    result: dict[str, Any] = {
        "ok": bool(postings) or not errors,
        "total_available": total,
        "returned": len(postings),
        "sources": chosen,
        "query": {"what": what, "where": where},
        "postings": [posting.model_dump() for posting in postings],
    }
    if errors:
        result["errors"] = errors
        if not postings:
            result["ok"] = False
            result["error"] = "; ".join(errors)
    store.put_cached(key, result)
    return result


def make_jobs_tool(settings: Settings, store: Store) -> BaseTool:
    @tool("search_jobs")
    def search_jobs(
        what: str,
        where: str = "",
        country: str = "",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> dict:
        """Search live job postings for a role and place.

        Args:
            what: Words to match in the posting, e.g. "data analyst" or "data analyst sql".
            where: Place name to match, e.g. "Bangalore" or "New York". Empty searches everywhere.
            country: Two-letter country code for Adzuna (us, gb, in, au, ca, de, fr, nl, sg, za).
            max_days_old: How recent postings must be, in days (1-365).
            results_per_page: 1-50.
            page: Result page, starting at 1.

        Returns a dict with ok, total_available, returned and postings. Each posting has id,
        title, company, location, description, salary_min, salary_max, salary_currency,
        salary_period, posted_date and url. If ok is false, read the error and try a
        different query rather than repeating the same one.

        Which board is queried is configured, not chosen by you. When the keyless boards
        answer, they are remote-work boards, so `location` often reads "Remote" or a country
        name, and the role words are matched against each posting locally.
        """
        source = settings.jobs_source.lower()
        use_adzuna = source == "adzuna" or (
            source == "auto" and bool(settings.adzuna_app_id and settings.adzuna_app_key)
        )
        if use_adzuna:
            return adzuna_search(
                settings=settings,
                store=store,
                what=what,
                where=where,
                country=country or settings.default_country,
                results_per_page=results_per_page,
                max_days_old=max_days_old,
                page=page,
            )
        return keyless_search(
            settings=settings,
            store=store,
            what=what,
            where=where,
            sources=[source] if source in KEYLESS_SOURCES else None,
            limit=max(1, min(results_per_page, 50)),
        )

    return search_jobs
