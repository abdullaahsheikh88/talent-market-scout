"""The graph.

    START -> intake -> (clear? plan : clarify -> refine -> plan)
              plan -> (approval pause, optional) -> fetch
             fetch -> (enough? analyse : broaden -> fetch, at most twice)
           analyse -> extract_batch x N (parallel) -> aggregate -> write_brief -> END

Both routing decisions are conditional edges, the two pauses are interrupt(), and the
checkpointer makes a paused run resumable on its own thread.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langchain_core.tools import BaseTool

from .config import Settings
from .llm import ChatModel
from .nodes import (
    aggregate,
    approve_plan,
    clarify,
    extract_batch,
    fan_out_batches,
    fetch,
    intake,
    make_plan,
    refine,
    write_brief,
)
from .nodes.fetch import broaden, enough
from .state import ScoutState


def route_after_intake(state: dict) -> str:
    clarity = state.get("clarity") or {}
    return "plan" if clarity.get("is_clear") else "clarify"


def route_after_plan(state: dict, settings: Settings) -> str:
    if settings.plan_approval and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch"


def route_after_fetch(state: dict, settings: Settings) -> str:
    return "analyse" if enough(state, settings) else "broaden"


def build_graph(
    llm: ChatModel,
    jobs_tool: BaseTool,
    settings: Settings,
    checkpointer=None,
):
    graph = StateGraph(ScoutState)

    graph.add_node("intake", intake(llm))
    graph.add_node("clarify", clarify)
    graph.add_node("refine", refine(llm))
    graph.add_node("plan", make_plan(llm, settings))
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("fetch", fetch(llm, jobs_tool, settings))
    graph.add_node("broaden", broaden)
    graph.add_node("analyse", lambda state: {})  # routing point, fans out below
    graph.add_node("extract_batch", extract_batch(llm))
    graph.add_node("aggregate", aggregate(settings))
    graph.add_node("write_brief", write_brief(llm))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, {"plan": "plan", "clarify": "clarify"}
    )
    graph.add_edge("clarify", "refine")
    graph.add_edge("refine", "plan")
    graph.add_conditional_edges(
        "plan",
        lambda state: route_after_plan(state, settings),
        {"approve_plan": "approve_plan", "fetch": "fetch"},
    )
    graph.add_edge("approve_plan", "fetch")
    graph.add_conditional_edges(
        "fetch",
        lambda state: route_after_fetch(state, settings),
        {"analyse": "analyse", "broaden": "broaden"},
    )
    graph.add_edge("broaden", "fetch")
    graph.add_conditional_edges(
        "analyse",
        lambda state: fan_out_batches(state, settings),
        ["extract_batch", "aggregate"],
    )
    graph.add_edge("extract_batch", "aggregate")
    graph.add_edge("aggregate", "write_brief")
    graph.add_edge("write_brief", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
