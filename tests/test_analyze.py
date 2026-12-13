"""Unit tests for the pure-Python analyze node."""

from datetime import datetime, timedelta, timezone

from scout.nodes.analyze import run_analyze
from scout.schemas import JobPosting, PostingTag


def _posting(job_id: str, company: str, sal_min: float | None, predicted: bool = False) -> JobPosting:
    return JobPosting(
        id=job_id,
        title="Data Analyst",
        company=company,
        location="Bangalore",
        salary_min=sal_min,
        salary_max=sal_min,
        salary_is_predicted=predicted,
        salary_period="annual" if sal_min else "unknown",
        description="SQL and Python",
        created=datetime.now(timezone.utc) - timedelta(days=2),
        url=f"https://example.com/{job_id}",
    )


def test_analyze_matches_manual_computation_and_excludes_irrelevant():
    postings = [
        _posting("1", "Acme", 1_000_000),
        _posting("2", "Beta", 1_200_000),
        _posting("3", "Gamma", 1_400_000),
        _posting("4", "Delta", 1_600_000),
        _posting("5", "IrrelevantCo", 9_999_999),
    ]
    tags = {
        "1": PostingTag(id="1", is_relevant=True, skills=["Postgres", "SQL"]),
        "2": PostingTag(id="2", is_relevant=True, skills=["PostgreSQL"]),
        "3": PostingTag(id="3", is_relevant=True, skills=["SQL"]),
        "4": PostingTag(id="4", is_relevant=True, skills=["Python"]),
        "5": PostingTag(id="5", is_relevant=False, skills=["Java"]),
    }

    out = run_analyze({"postings": postings, "posting_tags": tags, "currency": "INR", "country_code": "in"})
    a = out["analysis"]

    assert a.total_relevant == 4
    assert a.distinct_employers == 4
    assert a.postings_with_salary == 4
    assert a.salary_median == 1_300_000.0
    assert a.salary_currency == "INR"
    assert a.top_skills[0].canonical_name in {"PostgreSQL", "SQL"}
    assert all(s.canonical_name != "Java" for s in a.top_skills)


def test_analyze_handles_zero_relevant_postings_safely():
    out = run_analyze({"postings": [], "posting_tags": {}, "currency": "USD", "country_code": "us"})
    a = out["analysis"]
    assert a.total_relevant == 0
    assert a.postings_with_salary == 0
    assert a.salary_median is None
    assert any("0 relevant postings" in note for note in out["run_notes"])
