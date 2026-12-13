"""Intake node: parses a free-text hiring request into typed state and flags ambiguity."""

import logging
from typing import Any

from scout.config import currency_for_country
from scout.llm import get_llm, invoke_structured
from scout.prompts import INTAKE_PROMPT
from scout.schemas import IntakeResult
from scout.state import AgentState

logger = logging.getLogger(__name__)


def run_intake(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Parse raw_request into role/location/country/currency and 0-3 clarifying questions."""
    logger.info("Running node: intake")
    raw_request = state.get("raw_request", "")
    if not raw_request or not raw_request.strip():
        raise ValueError("Hiring request cannot be empty.")

    client = llm or get_llm()
    messages = INTAKE_PROMPT.format_messages(raw_request=raw_request.strip())

    try:
        parsed = invoke_structured(client, IntakeResult, messages)
    except Exception as exc:
        # Safe default keeps the graph moving with a clarify prompt instead of crashing on LLM failure.
        return {
            "role": raw_request.strip(),
            "location": "",
            "seniority": None,
            "remote": None,
            "country_code": "us",
            "currency": currency_for_country("us"),
            "needs_clarify": True,
            "clarify_questions": [
                "Which specific job title, seniority, and city/country should we search?"
            ],
            "errors": [f"intake LLM failed after retries ({exc}); used fallback clarify question."],
            "run_notes": ["Intake fell back to manual clarification due to an LLM error."],
        }

    country_code = parsed.country_code.strip().lower()
    # Adzuna uses 'gb' for the United Kingdom even if a model emits 'uk'.
    if country_code == "uk":
        country_code = "gb"
    currency = currency_for_country(country_code)

    questions = [q.strip() for q in parsed.clarify_questions if q.strip()][:3]
    needs_clarify = parsed.needs_clarify
    if needs_clarify and not questions:
        questions = ["Could you clarify the target specialization, seniority, or city?"]
    if not needs_clarify:
        questions = []

    return {
        "role": parsed.role.strip(),
        "location": parsed.location.strip(),
        "seniority": parsed.seniority.strip() if parsed.seniority else None,
        "remote": parsed.remote,
        "country_code": country_code,
        "currency": currency,
        "needs_clarify": needs_clarify,
        "clarify_questions": questions,
        "run_notes": [
            f"Intake parsed role='{parsed.role.strip()}', location='{parsed.location.strip()}', "
            f"country='{country_code}', currency='{currency}', needs_clarify={needs_clarify}."
        ],
    }


def make_intake_node(llm: Any = None):
    """Return a LangGraph node callable bound to an optional LLM (for testing)."""

    def intake_node(state: AgentState) -> dict[str, Any]:
        return run_intake(state, llm=llm)

    return intake_node
