"""Graph nodes. Each builder returns a plain function: (state) -> partial state."""

from .analyze import aggregate, extract_batch, fan_out_batches
from .brief import write_brief
from .clarify import clarify, refine
from .fetch import fetch
from .intake import intake
from .plan import approve_plan, make_plan

__all__ = [
    "aggregate",
    "approve_plan",
    "clarify",
    "extract_batch",
    "fan_out_batches",
    "fetch",
    "intake",
    "make_plan",
    "refine",
    "write_brief",
]
