"""Pure-Python analytics helpers (derived views, market stats, confidence, and verification)."""

from scout.schemas import JobPosting, PostingTag


def relevant(
    postings: list[JobPosting],
    posting_tags: dict[str, PostingTag],
) -> list[JobPosting]:
    """Return only postings tagged is_relevant=True.

    Derived on demand instead of stored in AgentState so broaden loops never leave
    postings and relevant_postings out of sync.
    """
    return [
        posting
        for posting in postings
        if posting.id in posting_tags and posting_tags[posting.id].is_relevant
    ]
