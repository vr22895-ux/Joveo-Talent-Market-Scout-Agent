# Rounting logic for the graph.

from typing import Literal
from scout import analytics
from scout.config import BROADEN_MAX, MIN_RELEVANT
from scout.state import AgentState

# Reads the flag set by intake so routing stays deterministic and testable without an LLM.
def should_clarify(state: AgentState) -> Literal["clarify", "plan"]:
    return "clarify" if state.get("needs_clarify") else "plan"

# whether to broaden based on relevance counts and whether we're out of budget.
# Derives relevant count via analytics.relevant so irrelevant ads never trick us into skipping broaden.
def should_broaden(state: AgentState) -> Literal["broaden", "analyze"]:
    rel = analytics.relevant(state.get("postings", []), state.get("posting_tags",{}))

    return "broaden" if len(rel) < MIN_RELEVANT and state.get("broaden_count", 0) < BROADEN_MAX else "analyze"