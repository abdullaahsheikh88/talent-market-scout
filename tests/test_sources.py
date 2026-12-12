"""Board adapters, tested against captured payloads: no network."""

import pytest

from scout.tools import sources
from scout.tools.sources import (
    is_relevant,
    location_ok,
    parse_salary_text,
    role_tokens,
    search_keyless,
)


def test_role_tokens_drop_seniority_words():
    assert role_tokens("Senior Data Analyst") == ["data", "analyst"]
    assert role_tokens("Software Engineer") == ["software", "engineer"]


def test_relevance_needs_every_role_word_in_the_title():
    assert is_relevant("Data Analyst", "sql python", "data analyst")
    assert is_relevant("Senior Data Analyst, Growth", "", "data analyst")
    assert not is_relevant("Data Engineer", "sql", "data analyst")
    assert not is_relevant("Detection Engineer", "data analyst", "data analyst"), \
        "tags alone must not rescue an unrelated title"


def test_location_filter_accepts_worldwide_postings():
    assert location_ok("Bangalore, India", "Bangalore")
    assert location_ok("Worldwide", "Bangalore"), "a worldwide role is open to that city"
    assert location_ok("USA", "Bangalore") is False
    assert location_ok("USA", ""), "no place asked means no filter"
    assert location_ok("US Only", "Remote"), "asking for remote accepts any remote posting"


def test_salary_text_parsing_is_conservative():
    assert parse_salary_text("$120k - $150k") == (120000, 150000, "USD", "year")
    assert parse_salary_text("£60,000") == (60000, 60000, "GBP", "year")
    assert parse_salary_text("OTE $25k - $35k") == (25000, 35000, "USD", "year")
    assert parse_salary_text("$45/hour") == (45, 45, "USD", "hour")
    assert parse_salary_text("Competitive") is None
    assert parse_salary_text("") is None


def test_remoteok_adapter_filters_and_normalises(monkeypatch):
    payload = [
        {"legal": "terms"},
        {
            "id": 111,
            "position": "Data Analyst",
            "company": "Acme",
            "location": "",
            "tags": ["sql", "python"],
            "description": "<p>Build dashboards with SQL</p>",
            "salary_min": 90000,
            "salary_max": 120000,
            "date": "2026-12-10T08:00:00+00:00",
            "url": "https://remoteok.com/remote-jobs/111",
        },
        {
            "id": 222,
            "position": "Account Executive",
            "company": "Beta",
            "location": "USA",
            "tags": ["sales"],
            "description": "Sell things",
            "date": "2026-12-10T08:00:00+00:00",
            "url": "https://remoteok.com/remote-jobs/222",
        },
    ]
    monkeypatch.setattr(sources, "_get_json", lambda url, params, timeout: (payload, None))
    result = sources.fetch_remoteok("data analyst", "", 10, 5)

    assert result.ok
    assert len(result.postings) == 1, "the sales role must not match a data analyst search"
    posting = result.postings[0]
    assert posting.id == "remoteok:111"
    assert posting.source == "remoteok"
    assert posting.salary_min == 90000
    assert posting.salary_currency == "USD"
    assert "<p>" not in posting.description


def test_remotive_adapter_reads_the_free_text_salary(monkeypatch):
    payload = {
        "jobs": [
            {
                "id": 9,
                "title": "Data Analyst",
                "company_name": "Gamma",
                "candidate_required_location": "Worldwide",
                "tags": ["sql"],
                "description": "<div>Analysis work</div>",
                "salary": "$80k - $95k",
                "publication_date": "2026-12-08T00:00:00",
                "url": "https://remotive.com/jobs/9",
            }
        ]
    }
    monkeypatch.setattr(sources, "_get_json", lambda url, params, timeout: (payload, None))
    result = sources.fetch_remotive("data analyst", "", 10, 5)
    assert result.postings[0].salary_min == 80000
    assert result.postings[0].salary_max == 95000
    assert result.postings[0].salary_period == "year"


def test_a_dead_board_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(sources, "_get_json", lambda url, params, timeout: (None, "HTTP 429"))
    postings, errors, total = search_keyless("data analyst", "", 10, 5, sources=["remoteok"])
    assert postings == []
    assert total == 0
    assert "remoteok" in errors[0] and "429" in errors[0]


def test_jobicy_maps_its_salary_fields(monkeypatch):
    payload = {
        "jobs": [
            {
                "id": 5,
                "jobTitle": "Data Analyst",
                "companyName": "Delta",
                "jobGeo": "Anywhere",
                "jobIndustry": ["Data Analysis"],
                "jobDescription": "<p>SQL and Python</p>",
                "annualSalaryMin": 70000,
                "annualSalaryMax": 90000,
                "salaryCurrency": "USD",
                "pubDate": "2026-12-11T00:00:00+00:00",
                "url": "https://jobicy.com/jobs/5",
            }
        ]
    }
    monkeypatch.setattr(sources, "_get_json", lambda url, params, timeout: (payload, None))
    result = sources.fetch_jobicy("data analyst", "", 10, 5)
    assert result.postings[0].salary_min == 70000
    assert result.postings[0].salary_currency == "USD"
