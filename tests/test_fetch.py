"""Offline unit tests for the fetch node using fixture-seeded cache and mocked tool-calling LLMs."""

from datetime import datetime, timezone

from langchain_core.messages import AIMessage, ToolMessage

from scout.nodes.fetch import run_fetch
from scout.schemas import JobPosting, SearchPlan
from scout.sources.cache import CallBudget


def _plan(title_variants: list[str] | None = None) -> SearchPlan:
    return SearchPlan(
        title_variants=title_variants or ["Data Analyst"],
        location="Bangalore",
        country_code="in",
        date_range_days=30,
        results_per_page=50,
        target_count=50,
    )


def _base_state(plan: SearchPlan | None = None, existing: list[JobPosting] | None = None) -> dict:
    return {
        "role": "Data Analyst",
        "location": "Bangalore",
        "country_code": "in",
        "search_plan": plan or _plan(),
        "postings": existing or [],
        "run_notes": [],
        "errors": [],
    }


def test_fetch_reads_fixture_cache_with_zero_live_calls(seeded_cache, test_budget, make_mock_llm):
    mock_llm = make_mock_llm(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "fetch_adzuna_postings",
                    "args": {"query": "Data Analyst", "page": 1},
                    "id": "tc_1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="Done fetching.", tool_calls=[]),
    )

    out = run_fetch(_base_state(), llm=mock_llm, cache=seeded_cache, budget=test_budget)

    assert len(out["postings"]) == 50
    assert test_budget.run_calls == 0
    assert test_budget.total_calls == 0

    # Verify the ToolMessage sent back to Gemini contains only the short summary (not raw JSON).
    second_call_messages = mock_llm.calls[1]
    tool_msgs = [m for m in second_call_messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "50 postings for 'Data Analyst' page 1"
    # Verify emitted tool args contain only query and page.
    assert set(mock_llm.calls[1][-2].tool_calls[0]["args"].keys()) == {"query", "page"}


def test_fetch_deduplicates_across_calls_and_existing_state(seeded_cache, test_budget, make_mock_llm):
    # Pre-seed state with the very first posting from the fixture to prove cross-round dedupe.
    raw_first = seeded_cache.get(
        seeded_cache.cache_key("data analyst", "bangalore", "in", 1, 30, 50)
    )[0]
    pre_existing = JobPosting(
        id=str(raw_first["id"]),
        title=raw_first["title"],
        created=datetime.now(timezone.utc),
        url=raw_first["redirect_url"],
    )

    mock_llm = make_mock_llm(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fetch_adzuna_postings", "args": {"query": "Data Analyst", "page": 1}, "id": "tc_1", "type": "tool_call"},
                {"name": "fetch_adzuna_postings", "args": {"query": "data analyst", "page": 1}, "id": "tc_2", "type": "tool_call"},
            ],
        ),
        AIMessage(content="Done.", tool_calls=[]),
    )

    out = run_fetch(_base_state(existing=[pre_existing]), llm=mock_llm, cache=seeded_cache, budget=test_budget)

    ids = [p.id for p in out["postings"]]
    assert len(ids) == 50
    assert len(set(ids)) == 50


def test_fetch_logs_per_run_cap_message(tmp_path, seeded_cache, make_mock_llm):
    budget = CallBudget(run_cap=0, total_limit=17, cache_dir=tmp_path / "b")
    mock_llm = make_mock_llm(
        AIMessage(
            content="",
            # Uncached query triggers budget.try_spend() -> blocked by per-run cap
            tool_calls=[
                {"name": "fetch_adzuna_postings", "args": {"query": "Uncached Niche Role", "page": 1}, "id": "tc_1", "type": "tool_call"}
            ],
        ),
    )

    out = run_fetch(_base_state(), llm=mock_llm, cache=seeded_cache, budget=budget)

    assert out["postings"] == []
    assert any("per-run cap" in note for note in out["run_notes"])


def test_fetch_logs_total_limit_message(tmp_path, seeded_cache, make_mock_llm):
    budget = CallBudget(run_cap=5, total_limit=0, cache_dir=tmp_path / "b")
    mock_llm = make_mock_llm(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fetch_adzuna_postings", "args": {"query": "Uncached Niche Role", "page": 1}, "id": "tc_1", "type": "tool_call"}
            ],
        ),
    )

    out = run_fetch(_base_state(), llm=mock_llm, cache=seeded_cache, budget=budget)

    assert out["postings"] == []
    assert any("total limit" in note for note in out["run_notes"])


def test_fetch_records_parse_errors_without_crashing(tmp_path, test_budget, make_mock_llm):
    from scout.sources.cache import DiskCache

    cache = DiskCache(cache_dir=tmp_path / "c")
    key = cache.cache_key("data analyst", "bangalore", "in", 1, 30, 50)
    cache.set(
        key,
        [
            {"id": "bad_1", "title": "Broken posting missing created and url"},
            {
                "id": "good_1",
                "title": "Data Analyst",
                "company": {"display_name": "Acme"},
                "location": {"display_name": "Bangalore"},
                "salary_min": 800000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
                "description": "SQL and Python",
                "created": "2026-12-01T10:00:00Z",
                "redirect_url": "https://example.com/job/1",
            },
        ],
    )

    mock_llm = make_mock_llm(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fetch_adzuna_postings", "args": {"query": "Data Analyst", "page": 1}, "id": "tc_1", "type": "tool_call"}
            ],
        ),
        AIMessage(content="Done.", tool_calls=[]),
    )

    out = run_fetch(_base_state(), llm=mock_llm, cache=cache, budget=test_budget)

    assert len(out["postings"]) == 1
    assert out["postings"][0].id == "good_1"
    assert out["postings"][0].salary_is_predicted is False
    assert out["postings"][0].salary_period == "annual"
    assert any("bad_1" in err for err in out["errors"])
