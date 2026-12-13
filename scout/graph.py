"""
Assembles the 9-node LangGraph StateGraph for the Talent Market Scout Agent.

Nodes (in execution order):
  intake → [clarify → apply_answers →] plan → fetch →
  filter_relevant → [broaden →] analyze → brief

Two conditional edges:
  should_clarify  : after intake  → "clarify" or "plan"
  should_broaden  : after filter_relevant → "broaden" or "analyze"

MemorySaver is the default checkpointer so the clarify pause can be
resumed within the same process on the same thread_id.
"""

from typing import Any
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from scout.nodes.apply_answers import make_apply_answers_node
from scout.nodes.clarify import clarify_node
from scout.nodes.intake import make_intake_node
from scout.routing import should_broaden, should_clarify
from scout.state import AgentState
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

def _stub_node(state: AgentState) -> dict:
     # Temporary pass-through for Phase 4 nodes so Checkpoint A runs end-to-end.
    return{}

def _stub_broaden(state: AgentState) -> dict:
    # Temporary stub so Checkpoint A exits the broaden loop after BROADEN_MAX tries.
    return {"broaden_count": state.get("broaden_count", 0) + 1}

def build_graph(
    llm: Any = None,
    cache: Any = None,
    budget: Any = None,
    checkpointer: Any = None,
):
    builder = StateGraph(AgentState)
    # Register all 9 nodes
    # Phase 2–3 nodes: fully implemented
    builder.add_node("intake", make_intake_node(llm))
    builder.add_node("clarify", clarify_node)
    builder.add_node("apply_answers", make_apply_answers_node(llm))

    # Phase 4 nodes: stubs for now so Checkpoint A runs end-to-end
    builder.add_node("plan",            _stub_node)
    builder.add_node("fetch",           _stub_node)
    builder.add_node("filter_relevant", _stub_node)
    builder.add_node("broaden", _stub_broaden)
    builder.add_node("analyze",         _stub_node)
    builder.add_node("brief",           _stub_node)

    # Add Edges
    # Entry Point
    builder.add_edge(START, "intake")

    # First conditional: clarify or skip straight to plan the search
    builder.add_conditional_edges(
        "intake",
        should_clarify,
        {"clarify": "clarify", "plan": "plan"},
    )

    # Clarify always flows into appyl_answers, then plan
    builder.add_edge("clarify", "apply_answers")
    builder.add_edge("apply_answers", "plan")

    #Linear flow through fetch and filter
    builder.add_edge("plan", "fetch")
    builder.add_edge("fetch", "filter_relevant")

    #Second conditional: broaden or proceed to analysis
    builder.add_conditional_edges(
        "filter_relevant",
        should_broaden,
        {"broaden": "broaden", "analyze": "analyze"},
    )

    # Broaden loops back to fetch (plan already exists, just widens it)
    builder.add_edge("broaden", "fetch")

    # Final Linear path to output
    builder.add_edge("analyze", "brief")
    builder.add_edge("brief", END)

    
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("scout.schemas", "SearchPlan"),
            ("scout.schemas", "JobPosting"),
            ("scout.schemas", "PostingTag"),
            ("scout.schemas", "SkillCount"),
            ("scout.schemas", "AnalysisResult"),
            ("scout.schemas", "Insight"),
            ("scout.schemas", "MarketBrief"),
        ]
    )

    # Accept an injected checkpointer (useful in tests) or fall back to MemorySaver.
    # MemorySaver keeps state in-process only; sufficient for the clarify pause.
    saver = checkpointer if checkpointer is not None else MemorySaver(serde=serde)
    return builder.compile(checkpointer=saver)
