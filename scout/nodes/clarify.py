from langgraph.types import interrupt
from scout.state import AgentState

# clarify_node has no LLM call (because LangGraph re-executes a paused node from line 1 on resume)
def clarify_node(state: AgentState) -> dict:
    answers = interrupt(state["clarify_questions"])
    return {"clarify_answers": answers}