"""Broaden node: widens the SearchPlan when too few relevant postings were found."""

import logging
from typing import Any

from pydantic import BaseModel, Field

from scout.config import ADZUNA_PAGE_SIZE, TARGET_COUNT
from scout.llm import get_llm, invoke_structured
from scout.prompts import BROADEN_PROMPT
from scout.schemas import SearchPlan
from scout.state import AgentState

logger = logging.getLogger(__name__)


class BroadenVariants(BaseModel):
    """Up to 2 broader job-title variants suggested by Gemini."""

    new_variants: list[str] = Field(
        default_factory=list,
        description="1 to 2 broader or adjacent job-title variants not already in existing_variants.",
    )


def run_broaden(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Widen date_range_days by 50%, clear seniority, add up to 2 title variants, and increment broaden_count."""
    logger.info("Running node: broaden")

    broaden_count = state.get("broaden_count", 0) + 1
    role = state.get("role", "").strip()
    location = state.get("location", "").strip()
    country_code = (state.get("country_code") or "us").strip().lower()

    plan = state.get("search_plan")
    if plan is None:
        plan = SearchPlan(
            title_variants=[role] if role else ["Engineer"],
            location=location,
            country_code=country_code,
            date_range_days=30,
            results_per_page=ADZUNA_PAGE_SIZE,
            target_count=TARGET_COUNT,
        )

    old_days = plan.date_range_days
    new_days = max(int(old_days * 1.5), old_days + 1)

    existing_variants = list(plan.title_variants)
    seen = {v.strip().lower() for v in existing_variants if v.strip()}
    added_variants: list[str] = []
    errors: list[str] = []

    # Only ask Gemini for new variants if there is room under the 5-variant cap.
    if len(existing_variants) < 5:
        client = llm or get_llm()
        messages = BROADEN_PROMPT.format_messages(
            role=role,
            location=location,
            existing_variants=existing_variants,
        )
        try:
            suggestion = invoke_structured(client, BroadenVariants, messages)
            for candidate in suggestion.new_variants:
                text = candidate.strip()
                key = text.lower()
                if text and key not in seen and len(added_variants) < 2 and len(existing_variants) < 5:
                    seen.add(key)
                    existing_variants.append(text)
                    added_variants.append(text)
        except Exception as exc:
            errors.append(f"broaden LLM failed after retries ({exc}); widened date range only.")

    widened_plan = plan.model_copy(
        update={
            "date_range_days": new_days,
            "title_variants": existing_variants[:5],
        }
    )

    notes = [
        f"Broaden retry #{broaden_count}: increased lookback from {old_days}d to {new_days}d, "
        f"cleared seniority filter, added title variants {added_variants or ['(none)']}."
    ]

    result: dict[str, Any] = {
        "broaden_count": broaden_count,
        "seniority": None,
        "search_plan": widened_plan,
        "run_notes": notes,
    }
    if errors:
        result["errors"] = errors
    return result


def make_broaden_node(llm: Any = None):
    """Return a LangGraph node callable bound to an optional LLM (for testing)."""

    def broaden_node(state: AgentState) -> dict[str, Any]:
        return run_broaden(state, llm=llm)

    return broaden_node
