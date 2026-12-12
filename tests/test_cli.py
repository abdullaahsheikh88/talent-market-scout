"""The CLI's resume loop and the files it writes."""

import json
from pathlib import Path

import pytest

from scout.cli import run

from .test_graph import brief_body, fake_tool, posting, settings, tool_call

from langchain_core.messages import AIMessage
from scout.llm import StubChat


def clear_stub():
    return StubChat(
        answers={
            "HiringRequest": {"role_title": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"},
            "ClarityCheck": {"is_clear": True, "questions": []},
            "SearchPlan": {"title_variants": ["data analyst"], "location": "Bangalore", "country_code": "in"},
            "BatchExtraction": lambda prompt: {"postings": [{"posting_id": item["posting_id"], "skills": ["Python"]} for item in json.loads(prompt)]},
            "BriefBody": brief_body(1),
        },
        tool_script=[tool_call(), AIMessage(content="", tool_calls=[])],
    )


def test_run_writes_every_output_file(tmp_path: Path):
    cfg = settings(target_postings=1, cache_path=tmp_path / "cache.sqlite3")
    state = run(
        "Data Analyst in Bangalore",
        out_dir=tmp_path / "run",
        settings=cfg,
        llm=clear_stub(),
        jobs_tool=fake_tool([posting("1")]),
        thread_id="test-clear",
    )

    out = tmp_path / "run"
    assert state["brief"]["role"] == "Data Analyst"
    for name in ("brief.json", "brief.md", "stats.json", "questions.md", "postings.jsonl", "run_log.md"):
        assert (out / name).exists(), name
    assert json.loads((out / "brief.json").read_text())["hiring_outlook"]
    assert (out / "questions.md").read_text().startswith("# Questions the agent asked")
    assert len((out / "postings.jsonl").read_text().strip().splitlines()) == 1


def test_run_resumes_an_ambiguous_request_from_the_answers_file(tmp_path: Path):
    def hiring_request(prompt):
        if "User's answers" in prompt:
            return {"role_title": "Software Engineer", "location": "Austin, Texas", "country_code": "us", "currency": "USD"}
        return {"role_title": "Engineer", "location": "Texas", "country_code": "us", "currency": "USD"}

    stub = StubChat(
        answers={
            "HiringRequest": hiring_request,
            "ClarityCheck": {
                "is_clear": False,
                "questions": [{"field": "role_title", "question": "Which kind of engineer?", "why_it_matters": "It changes the search."}],
            },
            "SearchPlan": {"title_variants": ["software engineer"], "location": "Austin", "country_code": "us"},
            "BatchExtraction": lambda prompt: {"postings": []},
            "BriefBody": brief_body(1),
        },
        tool_script=[tool_call("software engineer"), AIMessage(content="", tool_calls=[])],
    )
    cfg = settings(target_postings=1, cache_path=tmp_path / "cache.sqlite3")
    state = run(
        "Engineer in Texas",
        answers={"role_title": "software engineer", "location": "Austin, Texas"},
        out_dir=tmp_path / "run",
        settings=cfg,
        llm=stub,
        jobs_tool=fake_tool([posting("1", title="Software Engineer")]),
        thread_id="test-ambiguous",
    )

    assert state["brief"]["role"] == "Software Engineer"
    questions_md = (tmp_path / "run" / "questions.md").read_text()
    assert "Which kind of engineer?" in questions_md
    assert "software engineer" in questions_md


def test_run_without_answers_refuses_to_guess(tmp_path: Path):
    stub = StubChat(
        answers={
            "HiringRequest": {"role_title": "Engineer", "location": "Texas", "country_code": "us", "currency": "USD"},
            "ClarityCheck": {"is_clear": False, "questions": [{"field": "role_title", "question": "Which kind?", "why_it_matters": "x"}]},
        }
    )
    cfg = settings(cache_path=tmp_path / "cache.sqlite3")
    with pytest.raises(SystemExit):
        run("Engineer in Texas", settings=cfg, llm=stub, jobs_tool=fake_tool([]), thread_id="test-nofail")
