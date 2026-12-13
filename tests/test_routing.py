"""Unit tests for conditional graph routing decisions (clarify/skip and broaden/analyze)."""

from datetime import datetime, timezone

from scout.config import BROADEN_MAX, MIN_RELEVANT
from scout.routing import should_broaden, should_clarify
from scout.schemas import JobPosting, PostingTag


def _make_posting(job_id: str) -> JobPosting:
    return JobPosting(
        id=job_id,
        title="Data Analyst",
        created=datetime.now(timezone.utc),
        url=f"https://example.com/{job_id}",
    )


def _state_with_counts(relevant_count: int, irrelevant_count: int, broaden_count: int) -> dict:
    postings: list[JobPosting] = []
    tags: dict[str, PostingTag] = {}

    for i in range(relevant_count):
        jid = f"rel_{i}"
        postings.append(_make_posting(jid))
        tags[jid] = PostingTag(id=jid, is_relevant=True, skills=["SQL"])

    for i in range(irrelevant_count):
        jid = f"irr_{i}"
        postings.append(_make_posting(jid))
        # Irrelevant postings must be ignored by should_broaden even when total postings >= MIN_RELEVANT.
        tags[jid] = PostingTag(id=jid, is_relevant=False, skills=[])

    return {
        "postings": postings,
        "posting_tags": tags,
        "broaden_count": broaden_count,
    }


def test_should_clarify_routes_both_branches():
    assert should_clarify({"needs_clarify": True}) == "clarify"
    assert should_clarify({"needs_clarify": False}) == "plan"
    assert should_clarify({}) == "plan"


def test_should_broaden_at_relevant_count_boundaries():
    # 0 relevant postings -> broaden
    assert should_broaden(_state_with_counts(0, 0, broaden_count=0)) == "broaden"
    # 9 relevant (1 below MIN_RELEVANT=10), even with 20 irrelevant postings -> still broaden
    assert should_broaden(_state_with_counts(MIN_RELEVANT - 1, 20, broaden_count=0)) == "broaden"
    # Exactly MIN_RELEVANT (10) -> enough postings, proceed to analyze
    assert should_broaden(_state_with_counts(MIN_RELEVANT, 0, broaden_count=0)) == "analyze"


def test_should_broaden_respects_broaden_max_cap():
    # At broaden_count=1 (< BROADEN_MAX=2), still allowed to retry
    assert should_broaden(_state_with_counts(3, 0, broaden_count=BROADEN_MAX - 1)) == "broaden"
    # At broaden_count=2 (== BROADEN_MAX), stop retrying and analyze what we have
    assert should_broaden(_state_with_counts(3, 0, broaden_count=BROADEN_MAX)) == "analyze"
    # Even 0 relevant postings must proceed to analyze once retries are exhausted
    assert should_broaden(_state_with_counts(0, 0, broaden_count=BROADEN_MAX)) == "analyze"
