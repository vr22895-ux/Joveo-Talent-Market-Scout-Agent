"""Filter-relevant node: tags untagged postings in batches for relevance and raw skills."""

import logging
from typing import Any

from pydantic import BaseModel

from scout.config import TAG_BATCH_SIZE
from scout.llm import get_llm, invoke_structured
from scout.prompts import FILTER_PROMPT
from scout.schemas import JobPosting, PostingTag
from scout.state import AgentState

logger = logging.getLogger(__name__)


class PostingTagBatch(BaseModel):
    """Wrapper schema because Gemini structured output requires a root BaseModel."""

    tags: list[PostingTag]


def _format_batch(batch: list[JobPosting]) -> str:
    """Format a compact text block of postings so 30 ads fit comfortably in one prompt."""
    lines: list[str] = []
    for posting in batch:
        snippet = posting.description.replace("\n", " ").strip()[:400]
        lines.append(
            f"- id={posting.id} | title={posting.title} | company={posting.company or 'Unknown'} "
            f"| location={posting.location or 'Unknown'} | snippet={snippet}"
        )
    return "\n".join(lines)


def run_filter_relevant(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Tag only posting IDs absent from posting_tags in batches of TAG_BATCH_SIZE."""
    logger.info("Running node: filter_relevant")

    postings = state.get("postings", [])
    existing_tags = state.get("posting_tags", {})
    # Replacement dict starts from existing tags so prior rounds never need re-tagging.
    merged_tags: dict[str, PostingTag] = dict(existing_tags)

    untagged = [p for p in postings if p.id not in merged_tags]
    if not untagged:
        return {
            "posting_tags": merged_tags,
            "run_notes": ["Filter relevant: all postings already tagged."],
        }

    client = llm or get_llm()
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority") or "unspecified"
    remote_val = state.get("remote")
    remote = str(remote_val) if remote_val is not None else "unspecified"

    errors: list[str] = []
    num_batches = 0

    for start in range(0, len(untagged), TAG_BATCH_SIZE):
        batch = untagged[start : start + TAG_BATCH_SIZE]
        num_batches += 1
        expected_ids = {p.id for p in batch}
        messages = FILTER_PROMPT.format_messages(
            role=role,
            location=location,
            seniority=seniority,
            remote=remote,
            postings_block=_format_batch(batch),
        )

        try:
            batch_result = invoke_structured(client, PostingTagBatch, messages)
            for tag in batch_result.tags:
                if tag.id in expected_ids:
                    merged_tags[tag.id] = tag
        except Exception as exc:
            errors.append(
                f"filter_relevant batch {num_batches} failed after retries ({exc}); "
                f"marked {len(batch)} postings not relevant."
            )

        # Any ID omitted by the LLM defaults to not relevant so unverified ads never enter stats.
        for posting in batch:
            if posting.id not in merged_tags:
                merged_tags[posting.id] = PostingTag(id=posting.id, is_relevant=False, skills=[])
                errors.append(f"Posting {posting.id} missing from LLM tag output; marked not relevant.")

    new_relevant = sum(1 for p in untagged if merged_tags[p.id].is_relevant)
    total_relevant = sum(
        1 for p in postings if p.id in merged_tags and merged_tags[p.id].is_relevant
    )

    result: dict[str, Any] = {
        "posting_tags": merged_tags,
        "run_notes": [
            f"Filtered {len(untagged)} new postings in {num_batches} batch(es): "
            f"{new_relevant} relevant (total relevant: {total_relevant}/{len(postings)})."
        ],
    }
    if errors:
        result["errors"] = errors
    return result


def make_filter_relevant_node(llm: Any = None):
    """Return a LangGraph node callable bound to an optional LLM (for testing)."""

    def filter_relevant_node(state: AgentState) -> dict[str, Any]:
        return run_filter_relevant(state, llm=llm)

    return filter_relevant_node
