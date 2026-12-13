"""Analyze node: computes deterministic market statistics from relevant postings."""

import logging
from typing import Any

from scout import analytics
from scout.config import MIN_RELEVANT, currency_for_country
from scout.state import AgentState

logger = logging.getLogger(__name__)


def run_analyze(state: AgentState) -> dict[str, Any]:
    """Run pure-Python stats and skill canonicalisation on relevant postings."""
    logger.info("Running node: analyze")

    postings = state.get("postings", [])
    posting_tags = state.get("posting_tags", {})
    country_code = (state.get("country_code") or "us").strip().lower()
    currency = state.get("currency") or currency_for_country(country_code)

    relevant_postings = analytics.relevant(postings, posting_tags)
    stats = analytics.compute_stats(relevant_postings, currency=currency)
    top_skills = analytics.canonicalise_skills(relevant_postings, posting_tags)
    analysis = stats.model_copy(update={"top_skills": top_skills})

    notes: list[str] = []
    if analysis.total_relevant == 0:
        notes.append("Analysis found 0 relevant postings after filtering/broadening; all metrics are zeroed.")
    else:
        if analysis.total_relevant < MIN_RELEVANT:
            notes.append(
                f"Shortfall: only {analysis.total_relevant} relevant postings found "
                f"(below minimum {MIN_RELEVANT}); affected insights carry Low confidence."
            )
        if analysis.postings_with_salary == 0:
            notes.append(
                "Salary disclosure note: 0 relevant postings disclosed non-predicted pay; salary band omitted."
            )
        notes.append(
            f"Analysis complete: {analysis.total_relevant} relevant postings, "
            f"{analysis.distinct_employers} distinct employers, "
            f"{analysis.postings_with_salary} with disclosed non-predicted pay."
        )

    return {
        "analysis": analysis,
        "run_notes": notes,
    }


def analyze_node(state: AgentState) -> dict[str, Any]:
    """LangGraph node entry point for analyze."""
    return run_analyze(state)
