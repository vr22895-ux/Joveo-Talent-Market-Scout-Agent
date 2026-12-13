"""Offline unit tests for the broaden node (counter, 1.5x date range, seniority, unique variants)."""

from scout.nodes.broaden import BroadenVariants, run_broaden
from scout.schemas import SearchPlan


def _base_state(variants: list[str] | None = None, broaden_count: int = 0) -> dict:
    return {
        "role": "Audio Rust Engineer",
        "location": "Bangalore",
        "seniority": "Senior",
        "country_code": "in",
        "broaden_count": broaden_count,
        "search_plan": SearchPlan(
            title_variants=variants or ["Audio Rust Engineer", "Rust Developer"],
            location="Bangalore",
            country_code="in",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        "run_notes": [],
        "errors": [],
    }


def test_broaden_widens_dates_clears_seniority_and_adds_up_to_two_unique_variants(make_mock_llm):
    mock_llm = make_mock_llm(
        BroadenVariants(
            new_variants=[
                "Rust Developer",        # duplicate of existing -> must be skipped
                "Systems Engineer",      # new #1
                "Embedded Engineer",     # new #2
                "Backend Engineer",      # 3rd new -> must be ignored (max +2)
            ]
        )
    )

    out = run_broaden(_base_state(), llm=mock_llm)

    assert out["broaden_count"] == 1
    assert out["seniority"] is None
    assert out["search_plan"].date_range_days == 45
    assert out["search_plan"].title_variants == [
        "Audio Rust Engineer",
        "Rust Developer",
        "Systems Engineer",
        "Embedded Engineer",
    ]
    assert len(out["search_plan"].title_variants) <= 5
    assert any("45d" in note and "cleared seniority" in note for note in out["run_notes"])


def test_broaden_respects_max_five_variants_total(make_mock_llm):
    mock_llm = make_mock_llm(
        BroadenVariants(new_variants=["Extra Title 1", "Extra Title 2"])
    )
    out = run_broaden(
        _base_state(variants=["Title 1", "Title 2", "Title 3", "Title 4"]),
        llm=mock_llm,
    )
    assert len(out["search_plan"].title_variants) == 5
    assert out["search_plan"].title_variants[-1] == "Extra Title 1"
