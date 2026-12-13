"""Apply-answers node: merges the user's clarify reply into state and logs assumptions."""

import logging
from typing import Any

from pydantic import BaseModel, Field

from scout.config import currency_for_country
from scout.llm import get_llm, invoke_structured
from scout.prompts import APPLY_ANSWERS_PROMPT
from scout.state import AgentState

logger = logging.getLogger(__name__)


class ClarifyMerge(BaseModel):
    """Structured output merging user answers back into the search fields."""

    role: str = Field(description="Updated or preserved job role.")
    location: str = Field(description="Updated or preserved target location.")
    seniority: str | None = Field(default=None, description="Updated or preserved seniority.")
    remote: bool | None = Field(default=None, description="Updated or preserved remote preference.")
    country_code: str = Field(description="Two-letter lowercase Adzuna country code.")
    still_vague: bool = Field(
        default=False,
        description="True if the reply left part of the request ambiguous.",
    )
    assumption: str | None = Field(
        default=None,
        description="Short assumption made when still_vague is True.",
    )


def run_apply_answers(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Merge clarify_answers into role/location/seniority and record Q&A in run_notes."""
    logger.info("Running node: apply_answers")

    questions = state.get("clarify_questions", [])
    raw_answers = state.get("clarify_answers")
    answers_text = str(raw_answers).strip() if raw_answers is not None else ""

    prior_role = state.get("role", "")
    prior_location = state.get("location", "")
    prior_seniority = state.get("seniority")
    prior_remote = state.get("remote")
    prior_country = state.get("country_code", "us")
    prior_currency = state.get("currency", currency_for_country(prior_country))

    qa_note = f"Clarifying Q&A — Questions: {questions} | Answer: '{answers_text or '(no answer)'}'"

    if not answers_text:
        return {
            "run_notes": [
                qa_note,
                "Assumption: User gave an empty reply; kept original role and location.",
            ],
        }

    client = llm or get_llm()
    formatted_questions = "\n".join(f"- {q}" for q in questions) or "(none)"
    messages = APPLY_ANSWERS_PROMPT.format_messages(
        role=prior_role,
        location=prior_location,
        seniority=prior_seniority,
        remote=prior_remote,
        country_code=prior_country,
        questions=formatted_questions,
        answers=answers_text,
    )

    try:
        merged = invoke_structured(client, ClarifyMerge, messages)
    except Exception as exc:
        # Preserve prior fields on LLM failure so a transient error does not erase intake work.
        return {
            "errors": [f"apply_answers LLM failed after retries ({exc}); kept original fields."],
            "run_notes": [
                qa_note,
                "Assumption: Could not parse clarifying reply due to LLM error; kept original fields.",
            ],
        }

    role = merged.role.strip() or prior_role
    location = merged.location.strip() or prior_location
    seniority = merged.seniority.strip() if merged.seniority else prior_seniority
    remote = merged.remote if merged.remote is not None else prior_remote

    country_code = merged.country_code.strip().lower() or prior_country
    if country_code == "uk":
        country_code = "gb"
    currency = currency_for_country(country_code) if country_code else prior_currency

    notes = [qa_note]
    if merged.still_vague or merged.assumption:
        assumption_text = (merged.assumption or "Reply remained broad; using general scope.").strip()
        notes.append(f"Assumption after clarification: {assumption_text}")

    return {
        "role": role,
        "location": location,
        "seniority": seniority,
        "remote": remote,
        "country_code": country_code,
        "currency": currency,
        "run_notes": notes,
    }


def make_apply_answers_node(llm: Any = None):
    """Return a LangGraph node callable bound to an optional LLM (for testing)."""

    def apply_answers_node(state: AgentState) -> dict[str, Any]:
        return run_apply_answers(state, llm=llm)

    return apply_answers_node
