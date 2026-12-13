"""Graph integration tests (Checkpoint A: clear path, clarify pause/resume, state persistence)."""

from langgraph.types import Command

from scout.graph import build_graph
from scout.nodes.apply_answers import ClarifyMerge
from scout.schemas import IntakeResult, SearchPlan


def _initial_state(raw_request: str, search_plan: SearchPlan | None = None) -> dict:
    return {
        "raw_request": raw_request,
        "role": "",
        "location": "",
        "seniority": None,
        "remote": None,
        "country_code": "",
        "currency": "",
        "needs_clarify": False,
        "clarify_questions": [],
        "clarify_answers": None,
        "search_plan": search_plan,
        "postings": [],
        "posting_tags": {},
        "broaden_count": 0,
        "analysis": None,
        "brief": None,
        "brief_json_path": None,
        "brief_md_path": None,
        "run_notes": [],
        "errors": [],
    }


def test_graph_clear_path_never_interrupts(make_mock_llm):
    mock_llm = make_mock_llm(
        IntakeResult(
            role="Data Analyst",
            location="Bangalore",
            seniority=None,
            remote=None,
            country_code="in",
            needs_clarify=False,
            clarify_questions=[],
        )
    )
    graph = build_graph(llm=mock_llm)
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=config)

    assert "__interrupt__" not in result
    assert result["role"] == "Data Analyst"
    assert result["location"] == "Bangalore"
    assert result["currency"] == "INR"
    assert len(mock_llm.calls) == 1


def test_graph_clarify_path_pauses_and_resumes(make_mock_llm):
    mock_llm = make_mock_llm(
        IntakeResult(
            role="Engineer",
            location="Texas",
            seniority=None,
            remote=None,
            country_code="us",
            needs_clarify=True,
            clarify_questions=[
                "What type of engineer?",
                "All of Texas or a specific city?",
            ],
        ),
        ClarifyMerge(
            role="Software Engineer",
            location="Austin, Texas",
            seniority="Senior",
            remote=None,
            country_code="us",
            still_vague=False,
            assumption=None,
        ),
    )
    graph = build_graph(llm=mock_llm)
    config = {"configurable": {"thread_id": "test-clarify-1"}}

    paused = graph.invoke(_initial_state("Engineer, Texas"), config=config)

    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value == [
        "What type of engineer?",
        "All of Texas or a specific city?",
    ]

    resumed = graph.invoke(
        Command(resume="Software Engineer in Austin, Senior"),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert resumed["role"] == "Software Engineer"
    assert resumed["location"] == "Austin, Texas"
    assert resumed["seniority"] == "Senior"
    assert resumed["clarify_answers"] == "Software Engineer in Austin, Senior"
    assert any("Software Engineer in Austin, Senior" in note for note in resumed["run_notes"])
    assert len(mock_llm.calls) == 2


def test_pydantic_objects_in_state_survive_pause_and_resume(make_mock_llm):
    mock_llm = make_mock_llm(
        IntakeResult(
            role="Engineer",
            location="Texas",
            seniority=None,
            remote=None,
            country_code="us",
            needs_clarify=True,
            clarify_questions=["Which engineering discipline?"],
        ),
        ClarifyMerge(
            role="Mechanical Engineer",
            location="Houston, Texas",
            seniority=None,
            remote=None,
            country_code="us",
            still_vague=False,
            assumption=None,
        ),
    )
    plan = SearchPlan(
        title_variants=["Engineer", "Mechanical Engineer"],
        location="Texas",
        country_code="us",
        date_range_days=30,
        results_per_page=50,
        target_count=50,
    )
    graph = build_graph(llm=mock_llm)
    config = {"configurable": {"thread_id": "test-pydantic-1"}}

    paused = graph.invoke(_initial_state("Engineer, Texas", search_plan=plan), config=config)
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="Mechanical Engineer in Houston"), config=config)
    assert isinstance(resumed["search_plan"], SearchPlan)
    assert resumed["search_plan"].title_variants == ["Engineer", "Mechanical Engineer"]
