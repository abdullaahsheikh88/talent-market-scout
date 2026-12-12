"""The two judgment calls the brief asks for, written down as code.

Confidence tags and the hiring outlook are the parts of a market brief most likely to
be vibes. So both are defined here as thresholds, applied in Python, and the model is
told what they are. The model can propose; this file decides, and every override is
logged in the run notes.
"""

from __future__ import annotations

from .schemas import Confidence, MarketStats, Outlook

# Confidence rule, applied to every insight's evidence count.
HIGH_MIN_POSTINGS = 20
MEDIUM_MIN_POSTINGS = 6

# Outlook rule, from demand volume and how widely employers pay for the role.
THIN_MARKET_POSTINGS = 15
WIDE_PAY_SPREAD = 0.5  # (p75 - p25) / median


def confidence_for(evidence_count: int) -> Confidence:
    if evidence_count >= HIGH_MIN_POSTINGS:
        return "High"
    if evidence_count >= MEDIUM_MIN_POSTINGS:
        return "Medium"
    return "Low"


def confidence_reason(evidence_count: int, confidence: Confidence) -> str:
    if confidence == "High":
        return f"{evidence_count} postings agree, at or above the {HIGH_MIN_POSTINGS} threshold"
    if confidence == "Medium":
        return f"{evidence_count} postings, between the {MEDIUM_MIN_POSTINGS} and {HIGH_MIN_POSTINGS} thresholds"
    return f"{evidence_count} postings, below the {MEDIUM_MIN_POSTINGS} threshold"


def pay_spread(stats: MarketStats) -> float | None:
    salary = stats.salary
    if not salary.median or salary.p25 is None or salary.p75 is None or salary.median <= 0:
        return None
    return (salary.p75 - salary.p25) / salary.median


def suggested_outlook(stats: MarketStats) -> tuple[Outlook, str]:
    """A rule of thumb, not a verdict. The model may disagree, with a reason."""
    relevant = stats.relevant_postings
    spread = pay_spread(stats)

    if relevant < THIN_MARKET_POSTINGS:
        return (
            "Favourable",
            f"only {relevant} relevant postings in {stats.window_days} days, so demand is thin "
            "relative to a normal candidate pool",
        )
    if spread is None:
        return (
            "Competitive",
            f"{relevant} postings but too little pay data to judge scarcity",
        )
    if spread >= WIDE_PAY_SPREAD:
        return (
            "Hard to fill",
            f"{relevant} postings and pay spanning {spread:.0%} of the median, "
            "which reads as employers bidding for scarce people",
        )
    return (
        "Competitive",
        f"{relevant} postings with pay clustering within {spread:.0%} of the median, "
        "which reads as many employers chasing the same profile",
    )


def reconcile_insights(insights, stats: MarketStats) -> tuple[list, list[str]]:
    """Enforce the thresholds on the model's insights; return (insights, warnings)."""
    warnings: list[str] = []
    fixed = []
    for insight in insights:
        evidence = max(0, min(int(insight.evidence_count), stats.relevant_postings))
        expected = confidence_for(evidence)
        if evidence != insight.evidence_count:
            warnings.append(
                f"Insight evidence count clamped from {insight.evidence_count} to {evidence}: "
                f"the brief only had {stats.relevant_postings} postings"
            )
        if insight.confidence != expected:
            warnings.append(
                f"Confidence on '{insight.claim[:60]}...' changed from {insight.confidence} "
                f"to {expected} by the threshold rule"
            )
        fixed.append(
            insight.model_copy(
                update={
                    "evidence_count": evidence,
                    "confidence": expected,
                    "basis": insight.basis or confidence_reason(evidence, expected),
                }
            )
        )
    return fixed, warnings
