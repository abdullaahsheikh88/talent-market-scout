"""Graph tests. No API key, no network: a stub model and a fake jobs tool.

These cover the things that are easy to get wrong and hard to see: does a clear request
skip the pause, does a paused run resume with its state intact, does the broadening loop
stop after two tries, and does a dead API still produce a brief instead of a crash.
"""

import json

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.types import Command

from scout.config import Settings
from scout.graph import build_graph
from scout.llm import StubChat


def posting(pid, title="Data Analyst", company=None, salary=900000):
    return {
        "id": pid,
        "title": title,
        "company": company or f"Acme {pid}",
        "location": "Bangalore, India",
        "description": "We need Python, SQL and PostgreSQL. Power BI for dashboards.",
        "salary_min": salary,
        "salary_max": salary,
        "salary_currency": "INR",
        "salary_period": "year",
        "posted_date": "2026-12-10T00:00:00Z",
        "url": f"https://example.test/{pid}",
        "source": "adzuna:in",
    }


def fake_tool(payload):
    @tool("search_jobs")
    def search_jobs(
        what: str,
        where: str = "",
        country: str = "",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> dict:
        """Fake jobs search for tests."""
        if callable(payload):
            return payload(what)
        return {"ok": True, "total_available": len(payload), "returned": len(payload), "postings": payload}

    return search_jobs


def settings(**overrides):
    base = dict(
        openai_api_key="test",
        adzuna_app_id="test",
        adzuna_app_key="test",
        target_postings=3,
        max_postings=50,
        batch_size=2,
        max_fetch_attempts=3,
        plan_approval=False,
    )
    base.update(overrides)
    return Settings(**base)


def brief_body(evidence=2):
    return {
        "summary": "A steady market for data analysts in Bangalore.",
        "insights": [
            {
                "claim": "Python and SQL appear in every posting",
                "confidence": "High",
                "evidence_count": evidence,
                "basis": "counted in all postings",
            }
        ],
        "recommendations": {
            "job_title": "Data Analyst",
            "salary_band": "INR 900,000 - 900,000, median 900,000",
            "top_skills": ["Python", "SQL"],
        },
        "hiring_outlook": "Competitive",
        "outlook_reason": "Pay is clustered around the same band.",
    }


def run_graph(stub, tool, cfg, request, thread_id="t1"):
    app = build_graph(stub, tool, cfg)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
    state = app.invoke({"request_text": request, "api_errors": [], "batch_extractions": [], "log": []}, config)
    return app, config, state


def tool_call(what="data analyst", call_id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": what, "where": "Bangalore"}, "id": call_id}])


def test_clear_request_skips_the_pause_and_produces_a_brief():
    stub = StubChat(
        answers={
            "HiringRequest": {
                "role_title": "Data Analyst",
                "location": "Bangalore",
                "country_code": "in",
                "currency": "INR",
            },
            "ClarityCheck": {"is_clear": True, "ambiguous_fields": [], "questions": []},
            "SearchPlan": {
                "title_variants": ["data analyst", "business analyst"],
                "location": "Bangalore",
                "country_code": "in",
                "date_window_days": 30,
            },
            "BatchExtraction": lambda prompt: {
                "postings": [
                    {"posting_id": item["posting_id"], "skills": ["Python", "SQL"]}
                    for item in json.loads(prompt)
                ]
            },
            "BriefBody": brief_body(),
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )
    _, _, state = run_graph(stub, fake_tool([posting("1"), posting("2")]), settings(target_postings=1), "Data Analyst in Bangalore")

    assert "__interrupt__" not in state or not state["__interrupt__"]
    assert state["plan"]["attempts"] == 0
    assert state["brief"]["role"] == "Data Analyst"
    assert state["brief"]["run_notes"]["questions_asked"] == []
    assert state["stats"]["relevant_postings"] == 2
    assert state["stats"]["salary"]["median"] == 900000
    assert state["brief_markdown"].startswith("# Talent market brief: Data Analyst in Bangalore")
    assert any("state pay" in warning for warning in state["brief"]["run_notes"]["warnings"]), \
        "a two-posting sample must say out loud that the band rests on almost nothing"


def test_ambiguous_request_pauses_then_resumes_from_the_same_point():
    def hiring_request(prompt):
        if "User's answers" in prompt:
            return {"role_title": "Software Engineer", "location": "Austin, Texas", "country_code": "us", "currency": "USD"}
        return {"role_title": "Engineer", "location": "Texas", "country_code": "us", "currency": "USD"}

    stub = StubChat(
        answers={
            "HiringRequest": hiring_request,
            "ClarityCheck": {
                "is_clear": False,
                "ambiguous_fields": ["role_title", "location"],
                "questions": [
                    {"field": "role_title", "question": "Which kind of engineer?", "why_it_matters": "The role changes the search."}
                ],
            },
            "SearchPlan": {"title_variants": ["software engineer"], "location": "Austin", "country_code": "us"},
            "BatchExtraction": lambda prompt: {"postings": []},
            "BriefBody": brief_body(1),
        },
        tool_script=[tool_call("software engineer"), AIMessage(content="", tool_calls=[])],
    )
    app, config, paused = run_graph(stub, fake_tool([posting("1")]), settings(), "Engineer in Texas")

    interrupts = paused.get("__interrupt__") or []
    assert interrupts, "the graph should pause on an ambiguous request"
    payload = interrupts[0].value
    assert payload["kind"] == "clarify"
    assert payload["questions"][0]["field"] == "role_title"

    resumed = app.invoke(Command(resume={"role_title": "software engineer", "location": "Austin, Texas"}), config)
    assert resumed["brief"]["role"] == "Software Engineer"
    assert resumed["brief"]["run_notes"]["answers_given"] == [
        "role_title: software engineer",
        "location: Austin, Texas",
    ]


def test_too_few_postings_broadens_twice_then_continues_with_a_note():
    stub = StubChat(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in", "date_window_days": 30},
            "BatchExtraction": lambda prompt: {"postings": []},
            "BriefBody": brief_body(2),
        },
        tool_script=[
            tool_call(call_id="c1"),
            AIMessage(content="", tool_calls=[]),
            tool_call(call_id="c2"),
            AIMessage(content="", tool_calls=[]),
        ],
    )
    _, _, state = run_graph(stub, fake_tool([posting("1"), posting("2")]), settings(target_postings=40), "Data Analyst in Bangalore")

    assert state["plan"]["attempts"] == 2
    notes = state["brief"]["run_notes"]
    assert notes["broadened"] is True
    assert notes["search_attempts"] == 3
    assert notes["postings_analysed"] == 2
    assert any("broaden" in line for line in state["log"])


def test_batches_split_and_merge_into_one_skill_count():
    stub = StubChat(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in"},
            "BatchExtraction": lambda prompt: {
                "postings": [
                    {"posting_id": item["posting_id"], "skills": ["Python", "Postgres"]}
                    for item in json.loads(prompt)
                ]
            },
            "BriefBody": brief_body(5),
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )
    five = [posting(str(index)) for index in range(5)]
    _, _, state = run_graph(stub, fake_tool(five), settings(target_postings=1, batch_size=2), "Data Analyst in Bangalore")

    skills = {stat["skill"]: stat["count"] for stat in state["stats"]["skills"]}
    assert skills["Python"] == 5
    assert skills["PostgreSQL"] == 5, "Postgres must merge into PostgreSQL across batches"


def test_a_failing_jobs_api_still_produces_a_brief():
    stub = StubChat(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in"},
            "BatchExtraction": lambda prompt: {"postings": []},
            "BriefBody": brief_body(0),
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )
    broken = fake_tool(lambda what: {"ok": False, "error": "HTTP 429", "postings": [], "total_available": 0})
    _, _, state = run_graph(stub, broken, settings(target_postings=40), "Data Analyst in Bangalore")

    assert state["stats"]["relevant_postings"] == 0
    assert any("429" in error for error in state["brief"]["run_notes"]["api_errors"])
    assert state["brief"]["summary"]


def test_a_model_that_cannot_write_the_brief_still_produces_one():
    class BrokenBrief(StubChat):
        def structured(self, schema, system, user, retries=2):
            if schema.__name__ == "BriefBody":
                from scout.llm import LLMError

                raise LLMError("malformed JSON twice")
            return super().structured(schema, system, user, retries)

    stub = BrokenBrief(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in"},
            "BatchExtraction": lambda prompt: {"postings": [{"posting_id": item["posting_id"], "skills": ["Python", "SQL"]} for item in json.loads(prompt)]},
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )
    _, _, state = run_graph(stub, fake_tool([posting("1"), posting("2")]), settings(target_postings=1), "Data Analyst in Bangalore")

    brief = state["brief"]
    assert brief["insights"], "the fallback brief must still carry the numbers"
    assert brief["recommendations"]["salary_band"].startswith("INR")
    assert any("numbers alone" in warning for warning in brief["run_notes"]["warnings"])
    assert brief["summary"].startswith("2 postings for Data Analyst in Bangalore")


def test_a_batch_that_fails_to_extract_skills_does_not_lose_the_pay_numbers():
    class BrokenSkills(StubChat):
        def structured(self, schema, system, user, retries=2):
            if schema.__name__ == "BatchExtraction":
                from scout.llm import LLMError

                raise LLMError("unparseable batch")
            return super().structured(schema, system, user, retries)

    stub = BrokenSkills(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in"},
            "BriefBody": brief_body(2),
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )
    _, _, state = run_graph(stub, fake_tool([posting("1"), posting("2")]), settings(target_postings=1), "Data Analyst in Bangalore")

    assert state["stats"]["relevant_postings"] == 2
    assert state["stats"]["salary"]["median"] == 900000
    assert state["stats"]["skills"] == []
    assert any("skill extraction failed" in warning for warning in state["brief"]["run_notes"]["warnings"])
