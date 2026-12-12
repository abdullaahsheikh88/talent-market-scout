from scout.confidence import confidence_for, reconcile_insights, suggested_outlook
from scout.schemas import EmployerCount, Insight, MarketStats, SalaryStats


def stats(relevant=30, median=1000000, p25=900000, p75=1100000, disclosed=20):
    return MarketStats(
        total_postings=relevant, relevant_postings=relevant, window_days=30,
        top_employers=[EmployerCount(company="Acme", count=3)],
        salary=SalaryStats(currency="INR", disclosed=disclosed, total=relevant,
                           disclosure_share=disclosed / relevant, median=median, p25=p25, p75=p75),
        skills=[],
    )


def test_confidence_thresholds():
    assert confidence_for(20) == "High"
    assert confidence_for(19) == "Medium"
    assert confidence_for(6) == "Medium"
    assert confidence_for(5) == "Low"


def test_model_confidence_is_overridden_by_the_rule():
    insights = [Insight(claim="Pay is around 1,000,000", confidence="High", evidence_count=3, basis="")]
    fixed, warnings = reconcile_insights(insights, stats())
    assert fixed[0].confidence == "Low"
    assert any("threshold rule" in warning for warning in warnings)


def test_evidence_count_cannot_exceed_the_sample():
    insights = [Insight(claim="Big sample", confidence="High", evidence_count=500, basis="")]
    fixed, warnings = reconcile_insights(insights, stats(relevant=30))
    assert fixed[0].evidence_count == 30
    assert any("clamped" in warning for warning in warnings)


def test_outlook_thin_market_is_favourable():
    outlook, reason = suggested_outlook(stats(relevant=8))
    assert outlook == "Favourable"
    assert "8 relevant postings" in reason


def test_outlook_wide_pay_spread_is_hard_to_fill():
    outlook, _ = suggested_outlook(stats(relevant=40, median=1000000, p25=600000, p75=1600000))
    assert outlook == "Hard to fill"


def test_outlook_tight_pay_spread_is_competitive():
    outlook, _ = suggested_outlook(stats(relevant=40, median=1000000, p25=950000, p75=1050000))
    assert outlook == "Competitive"
