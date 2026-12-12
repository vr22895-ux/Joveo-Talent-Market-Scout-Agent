"""Unit tests for DiskCache and CallBudget using temporary directories (zero live calls)."""

from scout.schemas import SearchPlan
from scout.sources.cache import CallBudget, DiskCache
from scout.tools import make_fetch_tool


def test_cache_set_get_and_miss(tmp_path):
    cache = DiskCache(cache_dir=tmp_path)
    key = cache.cache_key("Data Analyst", "Bangalore", "in", 1, 30, 50)

    assert cache.get(key) is None

    payload = [{"id": "123", "title": "Data Analyst"}]
    cache.set(key, payload)

    assert cache.get(key) == payload


def test_cache_key_normalises_case_and_whitespace():
    k1 = DiskCache.cache_key("Data Analyst", "Bangalore", "IN", 1, 30, 50)
    k2 = DiskCache.cache_key("  data analyst ", " bangalore  ", "in", 1, 30, 50)
    assert k1 == k2


def test_cache_key_differs_on_any_parameter():
    base = DiskCache.cache_key("data analyst", "bangalore", "in", 1, 30, 50)
    variants = [
        DiskCache.cache_key("business analyst", "bangalore", "in", 1, 30, 50),
        DiskCache.cache_key("data analyst", "mumbai", "in", 1, 30, 50),
        DiskCache.cache_key("data analyst", "bangalore", "us", 1, 30, 50),
        DiskCache.cache_key("data analyst", "bangalore", "in", 2, 30, 50),
        DiskCache.cache_key("data analyst", "bangalore", "in", 1, 45, 50),
        DiskCache.cache_key("data analyst", "bangalore", "in", 1, 30, 25),
    ]
    for variant in variants:
        assert variant != base


def test_call_budget_persists_across_instances_and_enforces_total_limit(tmp_path):
    budget1 = CallBudget(run_cap=5, total_limit=3, cache_dir=tmp_path)
    assert budget1.try_spend() is True
    assert budget1.try_spend() is True
    assert budget1.run_calls == 2
    assert budget1.total_calls == 2

    # A fresh instance simulates a second CLI run sharing the same persisted total counter.
    budget2 = CallBudget(run_cap=5, total_limit=3, cache_dir=tmp_path)
    assert budget2.total_calls == 2
    assert budget2.run_calls == 0
    assert budget2.try_spend() is True
    assert budget2.total_calls == 3

    # Fourth lifetime call hits total limit even though per-run cap (5) is not reached.
    assert budget2.try_spend() is False
    assert budget2.reason == "total limit"
    assert budget2.total_calls == 3


def test_call_budget_enforces_per_run_cap(tmp_path):
    budget = CallBudget(run_cap=2, total_limit=10, cache_dir=tmp_path)
    assert budget.try_spend() is True
    assert budget.try_spend() is True
    assert budget.try_spend() is False
    assert budget.reason == "per-run cap"
    assert budget.run_calls == 2
    assert budget.total_calls == 2


def test_fetch_tool_uses_seeded_cache_with_zero_live_calls(seeded_cache, test_budget):
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        date_range_days=30,
        results_per_page=50,
    )
    tool = make_fetch_tool(plan=plan, cache=seeded_cache, budget=test_budget)
    assert list(tool.args_schema.model_fields.keys()) == ["query", "page"]

    msg = tool.invoke({"name": "fetch_adzuna_postings", "args": {"query": "Data Analyst", "page": 1}, "id": "call_1", "type": "tool_call"})
    assert "50 postings for 'Data Analyst' page 1" == msg.content
    assert isinstance(msg.artifact, list) and len(msg.artifact) == 50
    assert test_budget.run_calls == 0
    assert test_budget.total_calls == 0

