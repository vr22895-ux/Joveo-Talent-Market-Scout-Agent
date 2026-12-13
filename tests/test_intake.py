"""Offline unit tests for the intake node using mocked LLMs."""

import pytest

from scout.nodes.intake import run_intake
from scout.schemas import IntakeResult


def _base_state(raw_request: str) -> dict:
    return {
        "raw_request": raw_request,
        "run_notes": [],
        "errors": [],
    }


def test_intake_clear_request_skips_clarify(make_mock_llm):
    mock_llm = make_mock_llm(
        IntakeResult(
            role="Data Analyst",
            location="Bangalore",
            seniority=None,
            remote=None,
            country_code="IN",
            needs_clarify=False,
            clarify_questions=["Ignored stray question"],
        )
    )

    update = run_intake(_base_state("Data Analyst, Bangalore"), llm=mock_llm)

    assert update["role"] == "Data Analyst"
    assert update["location"] == "Bangalore"
    assert update["country_code"] == "in"
    assert update["currency"] == "INR"
    assert update["needs_clarify"] is False
    assert update["clarify_questions"] == []
    assert len(mock_llm.calls) == 1


def test_intake_ambiguous_request_returns_1_to_3_questions(make_mock_llm):
    mock_llm = make_mock_llm(
        IntakeResult(
            role="Engineer",
            location="Texas",
            seniority=None,
            remote=None,
            country_code="us",
            needs_clarify=True,
            clarify_questions=[
                "Which engineering discipline?",
                "All of Texas or a specific city?",
                "What seniority?",
                "Extra 4th question should be trimmed",
            ],
        )
    )

    update = run_intake(_base_state("Engineer, Texas"), llm=mock_llm)

    assert update["needs_clarify"] is True
    assert 1 <= len(update["clarify_questions"]) <= 3
    assert update["currency"] == "USD"


def test_intake_empty_input_raises_before_any_llm_call(make_mock_llm):
    mock_llm = make_mock_llm()

    with pytest.raises(ValueError, match="empty"):
        run_intake(_base_state("   \n\t  "), llm=mock_llm)

    assert mock_llm.calls == []
