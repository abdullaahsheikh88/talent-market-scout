"""The graph state.

One typed dict, shared by every node. Fields fall into three groups:
  input      request_text, request, answers
  working    clarity, questions, plan, postings, batch, batch_extractions, stats
  output     brief, brief_markdown

`total=False` because a node only writes the keys it owns. Three keys use reducers
so that parallel or repeated writes accumulate instead of overwriting.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    run_id: str
    request_text: str

    # intake and the human-in-the-loop pause
    request: dict
    clarity: dict
    questions: list[dict]
    answers: dict
    plan_approved: bool

    # gathering
    plan: dict
    postings: list[dict]
    fetch_attempts: int
    api_errors: Annotated[list[str], operator.add]
    model_errors: Annotated[list[str], operator.add]

    # analysis
    batch: list[dict]
    batch_extractions: Annotated[list[dict], operator.add]
    stats: dict

    # output
    brief: dict
    brief_markdown: str
    log: Annotated[list[str], operator.add]
