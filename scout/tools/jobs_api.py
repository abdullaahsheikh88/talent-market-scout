"""The jobs API, exposed to the model as a LangChain tool.

The model decides what to search for; this module owns everything the model should
not have to think about: auth, retries, backoff, caching and normalising the vendor
payload into our own `Posting` shape.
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

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
MAX_DESCRIPTION_CHARS = 1200
RETRY_STATUSES = {429, 500, 502, 503, 504}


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

    key = Store.cache_key(kind="adzuna", country=country_code, params={k: v for k, v in params.items() if k not in ("app_id", "app_key")})
    cached = store.get_cached(key)
    if cached is not None:
        return {**cached, "cached": True}

    url = f"{ADZUNA_BASE}/{country_code}/search/{max(1, page)}"
    last_error = ""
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
    else:
        return {"ok": False, "error": f"jobs API unavailable after 3 attempts ({last_error})", "postings": [], "total_available": 0}

    raw_results = payload.get("results") or []
    postings = [p for p in (_normalise(item, country_code) for item in raw_results) if p]
    result = {
        "ok": True,
        "total_available": int(payload.get("count") or 0),
        "returned": len(postings),
        "country": country_code,
        "query": {"what": what, "where": where, "max_days_old": params["max_days_old"]},
        "postings": [p.model_dump() for p in postings],
    }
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
            where: Place name to match, e.g. "Bangalore" or "New York". Empty searches the whole country.
            country: Two-letter Adzuna country code (us, gb, in, au, ca, de, fr, nl, sg, za). Defaults to the configured country.
            max_days_old: How recent postings must be, in days (1-365).
            results_per_page: 1-50.
            page: Result page, starting at 1.

        Returns a dict with ok, total_available, returned, and postings. Each posting has
        id, title, company, location, description, salary_min, salary_max, salary_currency,
        salary_period, posted_date and url. If ok is false, read the error and try a
        different query rather than repeating the same one.
        """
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

    return search_jobs
