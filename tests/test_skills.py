from scout.skills import canonical, canonicalise, skill_counts


def test_variants_collapse_to_one_name():
    assert canonical("postgres") == "PostgreSQL"
    assert canonical("PostgreSQL") == "PostgreSQL"
    assert canonical("PowerBI") == "Power BI"
    assert canonical("  ms excel ") == "Excel"


def test_same_skill_twice_in_one_posting_counts_once():
    counted = canonicalise(["Postgres", "PostgreSQL", "sql"])
    assert counted == ["PostgreSQL", "SQL"]


def test_counts_are_per_posting_not_per_mention():
    per_posting = {"a": ["Python", "SQL"], "b": ["Python"], "c": ["Excel"]}
    stats = skill_counts(per_posting, relevant_postings=3)
    by_name = {stat.skill: stat for stat in stats}
    assert by_name["Python"].count == 2
    assert by_name["Python"].share == 0.667
    assert by_name["SQL"].count == 1
    assert [stat.skill for stat in stats][0] == "Python"


def test_junk_is_dropped():
    assert canonical("x") is None
    assert canonicalise(["", "  ", "r"]) == ["R"]
