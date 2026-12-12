"""Salary normalisation. Pure functions, no network, no model.

Design choice: we never convert currencies. Converting would mean inventing an FX
rate, and a rate is a number the brief would then present as evidence. Instead we
report one currency, count the postings we could not use, and say so.
"""

from __future__ import annotations

from statistics import median

from .schemas import Period, Posting, SalaryStats

# Hours a year, days a year: the two assumptions that turn a rate into a salary.
HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260

PERIODS_PER_YEAR: dict[Period, int] = {
    "year": 1,
    "month": 12,
    "week": 52,
    "day": DAYS_PER_YEAR,
    "hour": HOURS_PER_YEAR,
}

COUNTRY_CURRENCY = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "it": "EUR",
    "es": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
}


def annualise(value: float, period: Period) -> float:
    return float(value) * PERIODS_PER_YEAR[period]


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile. q in [0, 1]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def posting_salary(posting: Posting, currency: str) -> tuple[float, float] | None:
    """Annualised (min, max) in `currency`, or None when the posting cannot be used."""
    if posting.salary_min is None and posting.salary_max is None:
        return None
    if posting.salary_currency and posting.salary_currency.upper() != currency.upper():
        return None
    period: Period = posting.salary_period or "year"
    low = posting.salary_min if posting.salary_min is not None else posting.salary_max
    high = posting.salary_max if posting.salary_max is not None else posting.salary_min
    if low is None or high is None:
        return None
    low, high = annualise(low, period), annualise(high, period)
    if low <= 0 or high <= 0:
        return None
    if high < low:
        low, high = high, low
    return low, high


def salary_stats(postings: list[Posting], currency: str) -> SalaryStats:
    mids: list[float] = []
    other_currency = 0
    unparsed = 0
    predicted = 0
    for posting in postings:
        # Adzuna fills in an estimate when the employer states no pay. An estimate is
        # not a disclosure, so it must not inflate the disclosure share.
        if posting.salary_predicted and (posting.salary_min is not None or posting.salary_max is not None):
            predicted += 1
            continue
        pair = posting_salary(posting, currency)
        if pair is None:
            if posting.salary_min is None and posting.salary_max is None:
                unparsed += 1
            elif posting.salary_currency and posting.salary_currency.upper() != currency.upper():
                other_currency += 1
            else:
                unparsed += 1
            continue
        mids.append((pair[0] + pair[1]) / 2)

    total = len(postings)
    return SalaryStats(
        currency=currency,
        period="year",
        disclosed=len(mids),
        total=total,
        disclosure_share=round(len(mids) / total, 3) if total else 0.0,
        median=round(median(mids), 2) if mids else None,
        p25=round(percentile(mids, 0.25), 2) if mids else None,
        p75=round(percentile(mids, 0.75), 2) if mids else None,
        excluded_other_currency=other_currency,
        excluded_unparsed=unparsed,
        excluded_predicted=predicted,
    )
