"""Full end-to-end graph integration tests using fixture-seeded cache and mocked LLMs."""

from pathlib import Path
import re

from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.config import BROADEN_MAX
from scout.graph import build_graph
from scout.nodes.apply_answers import ClarifyMerge
from scout.nodes.broaden import BroadenVariants
from scout.nodes.filter_relevant import PostingTagBatch
from scout.schemas import (
    BriefNarrative,
    IntakeResult,
    MarketBrief,
    PostingTag,
    SearchPlan,
)
from scout.sources.cache import CallBudget, DiskCache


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


class ScriptedGraphLLM:
    """Schema-aware mock LLM that routes structured outputs and tool-calling turns cleanly."""

    def __init__(
        self,
        *,
        intake: IntakeResult,
        plan: SearchPlan,
        fetch_query: str,
        clarify_merge: ClarifyMerge | None = None,
        relevant_limit: int | None = None,
    ) -> None:
        self._intake = intake
        self._clarify_merge = clarify_merge
        self._plan = plan
        self._fetch_query = fetch_query
        self._relevant_limit = relevant_limit
        self._schema = None
        self._bound_tools = False
        self._fetch_round = 0
        self._tagged_so_far = 0

    def with_structured_output(self, schema, **kwargs):
        clone = self._clone()
        clone._schema = schema
        clone._bound_tools = False
        return clone

    def bind_tools(self, tools, **kwargs):
        clone = self._clone()
        clone._bound_tools = True
        clone._schema = None
        return clone

    def _clone(self):
        # Share mutable counters (_fetch_round, _tagged_so_far) across bound clones.
        return self

    def invoke(self, messages, **kwargs):
        if self._bound_tools:
            self._fetch_round += 1
            if self._fetch_round % 2 == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "fetch_adzuna_postings",
                            "args": {"query": self._fetch_query, "page": 1},
                            "id": f"tc_{self._fetch_round}",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Done fetching.", tool_calls=[])

        if self._schema is IntakeResult:
            return self._intake
        if self._schema is ClarifyMerge:
            assert self._clarify_merge is not None
            return self._clarify_merge
        if self._schema is SearchPlan:
            return self._plan
        if self._schema is PostingTagBatch:
            human_text = messages[-1].content
            ids = re.findall(r"id=([^\s|]+)", human_text)
            tags: list[PostingTag] = []
            for jid in ids:
                if self._relevant_limit is None or self._tagged_so_far < self._relevant_limit:
                    self._tagged_so_far += 1
                    tags.append(PostingTag(id=jid, is_relevant=True, skills=["SQL", "Python"]))
                else:
                    tags.append(PostingTag(id=jid, is_relevant=False, skills=[]))
            return PostingTagBatch(tags=tags)
        if self._schema is BroadenVariants:
            return BroadenVariants(new_variants=["Associate Analyst", "Junior Analyst"])
        if self._schema is BriefNarrative:
            # Return safe prose with no invented numbers so verifier keeps every sentence.
            return BriefNarrative(
                summary="Market summary grounded in fetched postings.",
                demand_text="Demand reflects the collected relevant postings.",
                pay_text="Pay summary reflects disclosed non-predicted postings.",
                skills_text="SQL and Python lead employer skill requests.",
                employers_text="Multiple active employers are hiring for this role.",
                recency_text="Recent postings show current hiring activity.",
                recommended_title=self._plan.title_variants[0],
                outlook_reason="Outlook reflects demand and employer signals.",
            )
        raise AssertionError(f"Unexpected schema requested: {self._schema}")


def test_full_clear_path_produces_market_brief(tmp_path, seeded_cache, test_budget):
    llm = ScriptedGraphLLM(
        intake=IntakeResult(
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            needs_clarify=False,
            clarify_questions=[],
        ),
        plan=SearchPlan(
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        fetch_query="data analyst",
    )
    graph = build_graph(llm=llm, cache=seeded_cache, budget=test_budget, samples_dir=tmp_path)
    config = {"configurable": {"thread_id": "e2e-clear-1"}}

    result = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=config)

    assert "__interrupt__" not in result
    assert test_budget.total_calls == 0
    assert result["broaden_count"] == 0
    assert len(result["postings"]) == 50

    brief = result["brief"]
    assert isinstance(brief, MarketBrief)
    assert len(brief.insights) == 5
    assert [ins.slot for ins in brief.insights] == ["demand", "pay", "skills", "employers", "recency"]
    assert Path(result["brief_json_path"]).exists()
    assert Path(result["brief_md_path"]).exists()


def test_full_clarify_path_pauses_resumes_and_produces_brief(tmp_path, seeded_cache, test_budget):
    llm = ScriptedGraphLLM(
        intake=IntakeResult(
            role="Engineer",
            location="Texas",
            country_code="us",
            needs_clarify=True,
            clarify_questions=[
                "What type of engineer?",
                "All of Texas or one city?",
            ],
        ),
        clarify_merge=ClarifyMerge(
            role="Engineer",
            location="Texas",
            seniority=None,
            remote=None,
            country_code="us",
            still_vague=True,
            assumption="Searched statewide across Texas for general engineering roles.",
        ),
        plan=SearchPlan(
            title_variants=["Engineer"],
            location="Texas",
            country_code="us",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        fetch_query="engineer",
    )
    graph = build_graph(llm=llm, cache=seeded_cache, budget=test_budget, samples_dir=tmp_path)
    config = {"configurable": {"thread_id": "e2e-clarify-1"}}

    paused = graph.invoke(_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value == [
        "What type of engineer?",
        "All of Texas or one city?",
    ]

    resumed = graph.invoke(
        Command(resume="Any engineering role across Texas"),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert test_budget.total_calls == 0
    brief = resumed["brief"]
    assert isinstance(brief, MarketBrief)
    assert len(brief.insights) == 5
    assert any("Any engineering role across Texas" in note for note in brief.run_notes)


def test_full_broaden_loop_stops_after_broaden_max(tmp_path):
    cache = DiskCache(cache_dir=tmp_path / "sparse_cache")
    budget = CallBudget(run_cap=0, total_limit=17, cache_dir=tmp_path / "sparse_cache")
    # Seed 3 postings on initial 30d lookup; broadened 45d/67d lookups hit run_cap=0 cleanly.
    key_30d = cache.cache_key("niche role", "austin", "us", 1, 30, 50)
    cache.set(
        key_30d,
        [
            {
                "id": f"niche_{i}",
                "title": "Niche Role",
                "company": {"display_name": f"Co{i}"},
                "location": {"display_name": "Austin"},
                "salary_is_predicted": "0",
                "created": "2026-12-10T10:00:00Z",
                "redirect_url": f"https://example.com/niche/{i}",
            }
            for i in range(3)
        ],
    )

    llm = ScriptedGraphLLM(
        intake=IntakeResult(
            role="Niche Role",
            location="Austin",
            country_code="us",
            needs_clarify=False,
            clarify_questions=[],
        ),
        plan=SearchPlan(
            title_variants=["Niche Role"],
            location="Austin",
            country_code="us",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        fetch_query="Niche Role",
        relevant_limit=3,
    )
    graph = build_graph(llm=llm, cache=cache, budget=budget, samples_dir=tmp_path / "out")
    result = graph.invoke(
        _initial_state("Niche Role, Austin"),
        config={"configurable": {"thread_id": "e2e-broaden-1"}},
    )

    assert result["broaden_count"] == BROADEN_MAX
    assert result["brief"].hiring_outlook == "Hard to fill"
    assert result["brief"].insights[0].posting_count == 3
    assert result["brief"].insights[0].confidence == "Low"


def test_pydantic_objects_in_state_survive_pause_and_resume(tmp_path, seeded_cache, test_budget):
    llm = ScriptedGraphLLM(
        intake=IntakeResult(
            role="Engineer",
            location="Texas",
            country_code="us",
            needs_clarify=True,
            clarify_questions=["Which engineering discipline?"],
        ),
        clarify_merge=ClarifyMerge(
            role="Engineer",
            location="Texas",
            seniority=None,
            remote=None,
            country_code="us",
            still_vague=False,
            assumption=None,
        ),
        plan=SearchPlan(
            title_variants=["Engineer"],
            location="Texas",
            country_code="us",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        fetch_query="engineer",
    )
    preloaded_plan = SearchPlan(
        title_variants=["Engineer", "Software Engineer"],
        location="Texas",
        country_code="us",
        date_range_days=30,
        results_per_page=50,
        target_count=50,
    )
    graph = build_graph(llm=llm, cache=seeded_cache, budget=test_budget, samples_dir=tmp_path)
    config = {"configurable": {"thread_id": "e2e-pydantic-1"}}

    paused = graph.invoke(_initial_state("Engineer, Texas", search_plan=preloaded_plan), config=config)
    assert "__interrupt__" in paused

    # Check state snapshot at the pause before resuming.
    snapshot = graph.get_state(config)
    assert isinstance(snapshot.values["search_plan"], SearchPlan)

    resumed = graph.invoke(Command(resume="Any engineer"), config=config)
    assert isinstance(resumed["brief"], MarketBrief)
