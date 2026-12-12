import operator
from typing import Annotated, TypedDict
from scout.schemas import AnalysisResult, JobPosting, MarketBrief, PostingTag, SearchPlan

class AgentState(TypedDict):
    # Intake Section
    raw_request: str
    role: str
    location: str
    seniority: str | None
    remote: bool | None
    country_code: str  # Adzuna country code, e.g. "in", "us"
    currency: str 

    # Clarify (Human In The Loop)
    needs_clarify: bool
    clarify_questions: list[str]
    clarify_answers: str | None

    # Plan / Fetch / Tag 
    search_plan: SearchPlan | None
    postings: list[JobPosting]   # plain replacement; fetch rebuilds the      deduplicated list each round, no append reducer
    posting_tags: dict[str, PostingTag]  # plain replacement; filter_relevant merges in newly tagged IDs; never shrinks
    broaden_count: int  # loop guard; starts at 0, capped at BROADEN_MAx

    # Output 
    analysis: AnalysisResult | None
    brief: MarketBrief | None
    brief_json_path: str | None
    brief_md_path: str | None   

    # Run metadata (append-only via operator.add)
    run_notes: Annotated[list[str], operator.add]  # LangGraph merges by concatenation, never overwrites; nodes append freely
    errors: Annotated[list[str], operator.add]     # same pattern; non-fatal errors land here without crashing the graph