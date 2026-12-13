"""Plan node: drafts an auditable SearchPlan before any Adzuna tool calls run."""

import logging
from typing import Any

from scout.config import ADZUNA_PAGE_SIZE, TARGET_COUNT, currency_for_country
from scout.llm import get_llm, invoke_structured
from scout.prompts import PLAN_PROMPT
from scout.schemas import SearchPlan
from scout.state import AgentState

logger = logging.getLogger(__name__)

# Helper to de-duplicate job title variants, keeping the first 1-5 unique, non-empty strings.
def _dedupe_variants(variants: list[str], fallback_role: str) -> list[str]:
    """Keep 1-5 unique, non-empty job-title variants preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    
    for item in variants:
        text = item.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    if not cleaned and fallback_role.strip():
        cleaned.append(fallback_role.strip())
    return cleaned[:5]

# Define the plan node - it creates a SearchPlan object from the clarified request.
def run_plan(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Create a SearchPlan with 1-5 title variants and log currency/date assumptions."""
    logger.info("Running node: plan")

    role = state.get("role", "").strip()
    location = state.get("location", "").strip()
    seniority = state.get("seniority")
    remote = state.get("remote")
    country_code = (state.get("country_code") or "us").strip().lower()
    currency = state.get("currency") or currency_for_country(country_code)
    clarify_answers = state.get("clarify_answers") or "(none)"

    client = llm or get_llm()
    messages = PLAN_PROMPT.format_messages(
        role=role,
        location=location,
        seniority=seniority or "unspecified",
        remote=remote if remote is not None else "unspecified",
        country_code=country_code,
        clarify_answers=clarify_answers,
    )

    notes: list[str] = []
    errors: list[str] = []

    try:
        draft = invoke_structured(client, SearchPlan, messages)
        variants = _dedupe_variants(draft.title_variants, role)
        plan_location = draft.location.strip() or location
        date_range = draft.date_range_days if draft.date_range_days > 0 else 30
        target_count = draft.target_count if draft.target_count > 0 else TARGET_COUNT
    except Exception as exc:
        # Safe deterministic plan ensures a transient LLM failure does not halt fetching.
        variants = _dedupe_variants([], role)
        plan_location = location
        date_range = 30
        target_count = TARGET_COUNT
        errors.append(f"plan LLM failed after retries ({exc}); used fallback SearchPlan.")
        notes.append("Plan fell back to single-title default SearchPlan due to LLM error.")

    # Python always controls results_per_page and country_code so the model cannot exceed API limits.
    plan = SearchPlan(
        title_variants=variants,
        location=plan_location,
        country_code=country_code,
        date_range_days=date_range,
        results_per_page=ADZUNA_PAGE_SIZE,
        target_count=target_count,
    )

    notes.append(
        f"SearchPlan: variants={plan.title_variants}, location='{plan.location}', "
        f"country='{plan.country_code}', lookback={plan.date_range_days}d, "
        f"target={plan.target_count}. Currency assumption: reporting local {currency} only (no FX conversion)."
    )

    result: dict[str, Any] = {
        "search_plan": plan,
        "run_notes": notes,
    }
    if errors:
        result["errors"] = errors
    return result


def make_plan_node(llm: Any = None):
    """Return a LangGraph node callable bound to an optional LLM (for testing)."""

    def plan_node(state: AgentState) -> dict[str, Any]:
        return run_plan(state, llm=llm)

    return plan_node
