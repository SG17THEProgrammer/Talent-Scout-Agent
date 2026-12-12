from datetime import datetime, timezone

from scout import analytics as A
from tests.fakes import make_postings


def test_aliases_merge_and_count_once_per_posting():
    posts = make_postings(2)
    ex = {"id0": {"skills": ["Postgres", "PostgreSQL", "SQL"]}, "id1": {"skills": ["postgresql"]}}
    s = A.skill_stats(posts, ex)
    top = {t["skill"]: t["postings"] for t in s["top"]}
    assert top["PostgreSQL"] == 2 and top["SQL"] == 1


def test_salary_normalisation_and_predicted_excluded():
    posts = [{"id": str(i), "salary_min": v, "salary_max": v, "salary_predicted": False} for i, v in enumerate([25, 5000, 80000])]
    posts.append({"id": "p", "salary_min": 100000, "salary_max": 100000, "salary_predicted": True})
    s = A.salary_stats(posts, "USD")
    assert s["disclosed_n"] == 3 and s["predicted_n"] == 1 and s["inferred_period_n"] == 2


def test_confidence_thresholds():
    assert A.conf_estimate(30) == "High" and A.conf_estimate(10) == "Medium" and A.conf_estimate(9) == "Low"
    assert A.conf_share(20, 50) == "High" and A.conf_share(4, 50) == "Low" and A.conf_share(10, 20) == "Medium"


def test_demand_stats():
    d = A.demand_stats(make_postings(30), datetime.now(timezone.utc))
    assert d["n"] == 30 and d["distinct_employers"] == 9
