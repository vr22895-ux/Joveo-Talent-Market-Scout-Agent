"""Offline unit tests for filter_relevant node (batching, untagged-only, missing IDs)."""

from datetime import datetime, timezone
import re

from scout.config import TAG_BATCH_SIZE
from scout.nodes.filter_relevant import PostingTagBatch, run_filter_relevant
from scout.schemas import JobPosting, PostingTag


def _make_posting(job_id: str, title: str = "Data Analyst") -> JobPosting:
    return JobPosting(
        id=job_id,
        title=title,
        company="Acme",
        location="Bangalore",
        description="Looking for SQL and Python skills.",
        created=datetime.now(timezone.utc),
        url=f"https://example.com/{job_id}",
    )


class EchoTagLLM:
    """Mock LLM that inspects each batch prompt and returns PostingTag for requested IDs."""

    def __init__(self, skip_ids: set[str] | None = None) -> None:
        self.skip_ids = skip_ids or set()
        self.batches_seen: list[list[str]] = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        human_text = messages[-1].content
        ids = re.findall(r"id=([^\s|]+)", human_text)
        self.batches_seen.append(ids)
        tags = [
            PostingTag(id=jid, is_relevant=True, skills=["SQL", "Python"])
            for jid in ids
            if jid not in self.skip_ids
        ]
        return PostingTagBatch(tags=tags)


def test_filter_sends_only_untagged_ids():
    postings = [_make_posting("1"), _make_posting("2"), _make_posting("3")]
    existing_tags = {
        "1": PostingTag(id="1", is_relevant=True, skills=["SQL"]),
        "2": PostingTag(id="2", is_relevant=False, skills=[]),
    }
    mock_llm = EchoTagLLM()

    out = run_filter_relevant(
        {"role": "Data Analyst", "location": "Bangalore", "postings": postings, "posting_tags": existing_tags},
        llm=mock_llm,
    )

    assert mock_llm.batches_seen == [["3"]]
    assert set(out["posting_tags"].keys()) == {"1", "2", "3"}
    assert out["posting_tags"]["2"].is_relevant is False


def test_filter_splits_over_200_postings_into_batches():
    postings = [_make_posting(f"job_{i}") for i in range(205)]
    mock_llm = EchoTagLLM()

    out = run_filter_relevant(
        {"role": "Data Analyst", "location": "Bangalore", "postings": postings, "posting_tags": {}},
        llm=mock_llm,
    )

    expected_batches = (205 + TAG_BATCH_SIZE - 1) // TAG_BATCH_SIZE
    assert len(mock_llm.batches_seen) == expected_batches
    assert all(len(b) <= TAG_BATCH_SIZE for b in mock_llm.batches_seen)
    assert len(out["posting_tags"]) == 205


def test_filter_missing_id_defaults_to_not_relevant_and_logs_error():
    postings = [_make_posting("a"), _make_posting("b"), _make_posting("c")]
    mock_llm = EchoTagLLM(skip_ids={"b"})

    out = run_filter_relevant(
        {"role": "Data Analyst", "location": "Bangalore", "postings": postings, "posting_tags": {}},
        llm=mock_llm,
    )

    assert out["posting_tags"]["a"].is_relevant is True
    assert out["posting_tags"]["b"].is_relevant is False
    assert out["posting_tags"]["b"].skills == []
    assert any("b" in err for err in out["errors"])


def test_filter_posting_tags_grows_across_two_rounds():
    round1_postings = [_make_posting("r1_1"), _make_posting("r1_2")]
    mock_llm = EchoTagLLM()

    out1 = run_filter_relevant(
        {"role": "Data Analyst", "location": "Bangalore", "postings": round1_postings, "posting_tags": {}},
        llm=mock_llm,
    )
    assert len(out1["posting_tags"]) == 2

    # Round 2 simulates broaden + fetch adding 2 new postings while keeping the first 2.
    round2_postings = round1_postings + [_make_posting("r2_1"), _make_posting("r2_2")]
    out2 = run_filter_relevant(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "postings": round2_postings,
            "posting_tags": out1["posting_tags"],
        },
        llm=mock_llm,
    )

    assert mock_llm.batches_seen == [["r1_1", "r1_2"], ["r2_1", "r2_2"]]
    assert set(out2["posting_tags"].keys()) == {"r1_1", "r1_2", "r2_1", "r2_2"}
