from scout.salary import annualise, percentile, salary_stats
from scout.schemas import Posting


def make(salary_min=None, salary_max=None, currency="INR", period="year", pid="1"):
    return Posting(
        id=pid, title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=salary_min, salary_max=salary_max,
        salary_currency=currency, salary_period=period,
    )


def test_annualise_handles_every_period():
    assert annualise(100, "hour") == 100 * 2080
    assert annualise(500, "day") == 500 * 260
    assert annualise(5000, "month") == 60000
    assert annualise(1000, "week") == 52000
    assert annualise(900000, "year") == 900000


def test_percentile_interpolates():
    assert percentile([], 0.5) is None
    assert percentile([10], 0.5) == 10
    assert percentile([0, 10], 0.5) == 5
    assert percentile([1, 2, 3, 4, 5], 0.25) == 2


def test_mixed_periods_are_annualised_before_averaging():
    stats = salary_stats(
        [make(100, 100, period="hour", pid="1"), make(1000000, 1000000, period="year", pid="2")],
        "INR",
    )
    assert stats.disclosed == 2
    # (208000 + 1000000) / 2
    assert stats.median == 604000


def test_other_currencies_are_counted_not_converted():
    stats = salary_stats([make(900000, 900000, pid="1"), make(90000, 90000, currency="USD", pid="2")], "INR")
    assert stats.disclosed == 1
    assert stats.excluded_other_currency == 1
    assert stats.median == 900000


def test_undisclosed_pay_is_counted_separately():
    stats = salary_stats([make(900000, 900000, pid="1"), make(pid="2")], "INR")
    assert stats.total == 2
    assert stats.disclosed == 1
    assert stats.disclosure_share == 0.5
    assert stats.excluded_unparsed == 1


def test_single_sided_range_uses_the_side_it_has():
    stats = salary_stats([make(None, 1200000, pid="1")], "INR")
    assert stats.disclosed == 1
    assert stats.median == 1200000


def test_estimated_pay_is_not_counted_as_disclosed():
    estimated = make(900000, 900000, pid="2").model_copy(update={"salary_predicted": True})
    stats = salary_stats([make(900000, 900000, pid="1"), estimated], "INR")
    assert stats.disclosed == 1
    assert stats.excluded_predicted == 1
    assert stats.disclosure_share == 0.5


def test_remote_markets_render_as_remote_not_as_a_place():
    from scout.render import where_phrase

    assert where_phrase("Bangalore") == "in Bangalore"
    assert where_phrase("Remote") == "(remote)"
    assert where_phrase("") == ""
