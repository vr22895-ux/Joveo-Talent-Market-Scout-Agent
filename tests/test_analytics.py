"""Unit tests for pure-Python market analytics, skill canonicalisation, confidence, outlook, and number verifier."""

from datetime import datetime, timedelta, timezone

from scout.analytics import (
    SKILL_ALIASES,
    assign_confidence,
    canonicalise_skills,
    compute_stats,
    decide_outlook,
    normalise_salary,
    verify_narrative_numbers,
)
from scout.config import HOURS_PER_YEAR, Settings
from scout.schemas import AnalysisResult, JobPosting, PostingTag


def _posting(
    job_id: str,
    *,
    company: str | None = "Acme",
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_is_predicted: bool = False,
    salary_period: str = "annual",
    days_ago: int = 1,
    now: datetime | None = None,
) -> JobPosting:
    ref = now or datetime(2026, 12, 10, tzinfo=timezone.utc)
    return JobPosting(
        id=job_id,
        title="Data Analyst",
        company=company,
        location="Bangalore",
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=salary_is_predicted,
        salary_period=salary_period,  # type: ignore[arg-type]
        description="",
        created=ref - timedelta(days=days_ago),
        url=f"https://example.com/{job_id}",
    )


def test_normalise_salary_handles_annual_hourly_predicted_and_missing():
    assert normalise_salary(_posting("1", salary_min=80_000, salary_max=100_000)) == 90_000.0
    assert normalise_salary(_posting("2", salary_min=50, salary_period="hourly")) == 50 * HOURS_PER_YEAR
    assert normalise_salary(_posting("3", salary_min=90_000, salary_is_predicted=True)) is None
    assert normalise_salary(_posting("4")) is None


def test_compute_stats_quartiles_employers_and_recency():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    postings = [
        _posting("1", company="Alpha", salary_min=100_000, salary_max=100_000, days_ago=2, now=now),
        _posting("2", company="Alpha", salary_min=200_000, salary_max=200_000, days_ago=5, now=now),
        _posting("3", company="Beta", salary_min=300_000, salary_max=300_000, days_ago=15, now=now),
        _posting("4", company="Gamma", salary_min=400_000, salary_max=400_000, days_ago=40, now=now),
        # Predicted salary and undisclosed salary must not count toward salary stats.
        _posting("5", company="Delta", salary_min=999_999, salary_is_predicted=True, days_ago=20, now=now),
        _posting("6", company=None, days_ago=3, now=now),
    ]

    stats = compute_stats(postings, currency="INR", now=now)

    assert stats.total_relevant == 6
    assert stats.distinct_employers == 4
    assert stats.top_employers[0] == "Alpha"
    assert stats.recency_7d == 3
    assert stats.recency_30d == 5
    assert stats.postings_with_salary == 4
    assert stats.share_disclosing_pay == 4 / 6
    assert stats.salary_median == 250_000.0
    assert stats.salary_p25 == 175_000.0
    assert stats.salary_p75 == 325_000.0


def test_compute_stats_unavailable_percentiles_when_fewer_than_4_salaries():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    postings = [
        _posting("1", salary_min=100_000, now=now),
        _posting("2", salary_min=200_000, now=now),
        _posting("3", salary_min=300_000, now=now),
    ]
    stats = compute_stats(postings, currency="USD", now=now)
    assert stats.postings_with_salary == 3
    assert stats.salary_median is None
    assert stats.salary_p25 is None
    assert stats.salary_p75 is None


def test_canonicalise_skills_merges_aliases_and_dedupes_within_posting():
    assert len(SKILL_ALIASES) >= 20

    postings = [_posting("1"), _posting("2")]
    tags = {
        # Posting 1 lists both "Postgres" and "PostgreSQL" -> must count once!
        "1": PostingTag(id="1", is_relevant=True, skills=["Postgres", "PostgreSQL", "JS", "sql"]),
        "2": PostingTag(id="2", is_relevant=True, skills=["postgresql", "JavaScript"]),
    }

    skills = canonicalise_skills(postings, tags)
    by_name = {s.canonical_name: s for s in skills}

    assert by_name["PostgreSQL"].count == 2
    assert set(by_name["PostgreSQL"].aliases_seen) == {"Postgres", "PostgreSQL", "postgresql"}
    assert by_name["JavaScript"].count == 2
    assert by_name["SQL"].count == 1


def test_assign_confidence_boundaries():
    assert assign_confidence(0) == "Low"
    assert assign_confidence(9) == "Low"
    assert assign_confidence(10) == "Medium"
    assert assign_confidence(29) == "Medium"
    assert assign_confidence(30) == "High"


def test_decide_outlook_all_branches():
    cfg = Settings(
        _env_file=None,
        COMPETITIVE_EMPLOYER_THRESHOLD=10,
        COMPETITIVE_RECENCY_SHARE=0.3,
    )

    def _analysis(total: int, employers: int, share_7d: float) -> AnalysisResult:
        return AnalysisResult(
            total_relevant=total,
            distinct_employers=employers,
            postings_with_salary=0,
            salary_currency="USD",
            share_disclosing_pay=0.0,
            recency_7d=0,
            recency_30d=total,
            recency_7d_share=share_7d,
        )

    assert decide_outlook(_analysis(40, 15, 0.5), broaden_count=2, settings=cfg) == "Hard to fill"
    assert decide_outlook(_analysis(24, 15, 0.5), broaden_count=0, settings=cfg) == "Hard to fill"
    assert decide_outlook(_analysis(30, 10, 0.1), broaden_count=0, settings=cfg) == "Competitive"
    assert decide_outlook(_analysis(30, 5, 0.3), broaden_count=0, settings=cfg) == "Competitive"
    assert decide_outlook(_analysis(30, 5, 0.2), broaden_count=0, settings=cfg) == "Favourable"


def test_verify_narrative_numbers_catches_unsupplied_and_passes_clean_text():
    supplied = [10, 0.4, 1200000]

    assert verify_narrative_numbers(
        "40% of the 10 postings pay around ₹1,200,000.",
        supplied,
    ) == []

    # Catches bare integer, comma number, percentage, and currency value.
    assert verify_narrative_numbers("There are 99 open jobs.", supplied) == ["99"]
    assert verify_narrative_numbers("Median pay is 1,500,000.", supplied) == ["1,500,000"]
    assert verify_narrative_numbers("85% disclose pay.", supplied) == ["85%"]
    assert verify_narrative_numbers("Salaries reach ₹950000.", supplied) == ["₹950000"]
