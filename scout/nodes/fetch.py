"""Step 3: plan the search, then let the model drive the tool.

The model chooses the queries and the page depth. Everything mechanical stays here:
the country and recency caps, the dedupe, the cap on how much of a tool result goes
back into the model's context, and the safety net if the model never calls the tool.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from ..config import Settings
from ..llm import ChatModel
from ..schemas import HiringRequest, Posting, SearchPlan

MAX_TOOL_STEPS = 5
SENIORITY_WORDS = {"junior", "jr", "senior", "sr", "lead", "principal", "staff", "intern", "graduate"}

FETCH_SYSTEM = """You are gathering job postings for a market brief.

You have one tool, search_jobs. Use it well:
- Use the plan's title variants as your `what` queries, most specific first.
- Put the plan's city in `where`. Leave `where` empty only when the plan says the whole country.
- Keep `max_days_old` at the plan's date window. Do not page beyond 2 pages per query.
- After each call you get a short summary, not the postings themselves. Use it to decide
  whether to search again with a different variant.
- Stop when the number of unique postings reaches the target, or after 4 searches,
  whichever comes first. Then reply with no tool call.

Never invent postings and never repeat a query that already failed.
"""


def _dedupe_key(posting: Posting) -> str:
    """Dedupe on the posting's own identity.

    Id first, URL second. We deliberately do not dedupe on title plus company: two
    genuinely separate openings at one employer would collapse into one and the brief
    would undercount demand. Agency reposts of the same job therefore count twice,
    which is a known limitation, recorded in the README.
    """
    if posting.id:
        return f"id:{posting.id}"
    if posting.url:
        return f"url:{posting.url.strip().rstrip('/')}"
    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    return f"t:{norm(posting.title)}|{norm(posting.company)}|{norm(posting.location)}"


def _widen_titles(titles: list[str]) -> list[str]:
    widened: list[str] = []
    for title in titles:
        words = [word for word in title.split() if word.lower() not in SENIORITY_WORDS]
        stripped = " ".join(words).strip()
        if stripped and stripped not in widened:
            widened.append(stripped)
        if stripped and not stripped.endswith("s") and f"{stripped}s" not in widened:
            widened.append(f"{stripped}s")
    return widened or titles


def fetch(llm: ChatModel, tool: BaseTool, settings: Settings):
    def node(state: dict) -> dict:
        plan = SearchPlan(**state["plan"])
        request = HiringRequest(**state["request"])

        collected: dict[str, Posting] = {}
        seen_keys: set[str] = set()
        for raw in state.get("postings", []):
            posting = Posting(**raw)
            collected[posting.id] = posting
            seen_keys.add(_dedupe_key(posting))

        errors: list[str] = []
        searches = 0
        messages = [
            SystemMessage(content=FETCH_SYSTEM),
            HumanMessage(
                content=(
                    "Search plan:\n"
                    + json.dumps(plan.model_dump(), indent=2)
                    + "\nHiring request:\n"
                    + json.dumps(request.model_dump(), indent=2)
                    + f"\nUnique postings already held: {len(collected)}"
                )
            ),
        ]

        for _ in range(MAX_TOOL_STEPS):
            reply = llm.decide_tool_calls(messages, [tool])
            messages.append(reply)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                args = dict(call.get("args") or {})
                args["country"] = plan.country_code
                if "where" not in args:
                    args["where"] = plan.location
                args["max_days_old"] = max(1, min(int(args.get("max_days_old") or plan.date_window_days), 365))
                try:
                    result = tool.invoke(args)
                except Exception as exc:  # a broken tool must not break the run
                    result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "postings": []}
                searches += 1

                if not result.get("ok"):
                    errors.append(str(result.get("error") or "unknown jobs API error"))
                added = 0
                for raw in result.get("postings", []):
                    try:
                        posting = Posting(**raw)
                    except Exception:
                        continue
                    key = _dedupe_key(posting)
                    if posting.id in collected or key in seen_keys:
                        continue
                    collected[posting.id] = posting
                    seen_keys.add(key)
                    added += 1

                # Feed back a summary, not the postings: 50 descriptions would eat the
                # context window and add nothing the model needs to choose a query.
                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "ok": result.get("ok", False),
                                "total_available": result.get("total_available", 0),
                                "returned": result.get("returned", 0),
                                "new_unique_postings": added,
                                "unique_held": len(collected),
                                "target": plan.target_postings,
                                "error": result.get("error"),
                            }
                        ),
                        tool_call_id=call.get("id", ""),
                    )
                )

        if searches == 0:
            # Safety net: the model refused to call the tool. Run the plan ourselves
            # rather than hand back an empty brief.
            errors.append("model made no tool calls; fell back to the plan's title variants")
            for variant in plan.title_variants[:2]:
                result = tool.invoke(
                    {
                        "what": variant,
                        "where": plan.location,
                        "country": plan.country_code,
                        "max_days_old": plan.date_window_days,
                    }
                )
                searches += 1
                if not result.get("ok"):
                    errors.append(str(result.get("error") or "unknown jobs API error"))
                for raw in result.get("postings", []):
                    posting = Posting(**raw)
                    key = _dedupe_key(posting)
                    if posting.id in collected or key in seen_keys:
                        continue
                    collected[posting.id] = posting
                    seen_keys.add(key)

        postings = list(collected.values())[: settings.max_postings]
        return {
            "postings": [p.model_dump() for p in postings],
            "fetch_attempts": plan.attempts,
            "api_errors": errors,
            "log": [f"fetch: attempt {plan.attempts + 1}, {searches} search(es), "
                    f"{len(postings)} unique postings"],
        }

    return node


def enough(state: dict, settings: Settings) -> bool:
    plan = SearchPlan(**state["plan"])
    held = len(state.get("postings") or [])
    broadens_allowed = max(0, settings.max_fetch_attempts - 1)
    if plan.attempts >= broadens_allowed:
        return True
    return held >= plan.target_postings


def broaden(state: dict) -> dict:
    """Widen the search once, then once more with the city dropped. At most twice."""
    plan = SearchPlan(**state["plan"])
    attempts = plan.attempts + 1
    updates: dict = {"attempts": attempts}
    notes: list[str] = []

    if attempts == 1:
        updates["date_window_days"] = min(365, plan.date_window_days * 2)
        updates["title_variants"] = _widen_titles(plan.title_variants)
        notes.append(f"widened the date window to {updates['date_window_days']} days and "
                     f"added title variants {updates['title_variants']}")
    else:
        updates["location"] = ""
        updates["date_window_days"] = min(365, plan.date_window_days * 2)
        notes.append("dropped the city filter and searched the whole country")

    widened = plan.model_copy(update=updates)
    return {"plan": widened.model_dump(), "log": [f"broaden #{attempts}: " + "; ".join(notes)]}
