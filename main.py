"""CLI entry point for the Talent Market Scout Agent."""

import argparse
import logging
import sys
import uuid

from langgraph.types import Command

from scout.config import get_settings
from scout.graph import build_graph
from scout.state import AgentState

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    """Configure plain-text logging from SCOUT_LOG_LEVEL (defaults to INFO)."""
    level = getattr(logging, level_name.strip().upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _initial_state(raw_request: str) -> AgentState:
    """Build a clean initial AgentState with all 20 typed fields initialized."""
    return {
        "raw_request": raw_request.strip(),
        "role": "",
        "location": "",
        "seniority": None,
        "remote": None,
        "country_code": "",
        "currency": "",
        "needs_clarify": False,
        "clarify_questions": [],
        "clarify_answers": None,
        "search_plan": None,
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


def _resolve_raw_request(role: str | None, location: str | None) -> str:
    """Combine CLI flags or prompt interactively when neither flag was provided."""
    if role is not None or location is not None:
        parts = [p.strip() for p in (role, location) if p and p.strip()]
        return ", ".join(parts)
    return input("Enter hiring request (e.g. 'Data Analyst, Bangalore'): ")


def _print_result(result: dict) -> None:
    """Display the generated brief if present, or Checkpoint A parsed state otherwise."""
    brief = result.get("brief")
    if brief is not None:
        print(f"\n=== Talent Market Brief: {brief.role} ({brief.location}) ===")
        print(f"Hiring Outlook: {brief.hiring_outlook} — {brief.hiring_outlook_reason}")
        print(f"Summary: {brief.summary}")
        if result.get("brief_json_path"):
            print(f"Saved JSON: {result['brief_json_path']}")
        if result.get("brief_md_path"):
            print(f"Saved Markdown: {result['brief_md_path']}")
        return

    # Shown during Checkpoint A before brief.py is wired into the graph.
    print("\n=== Scout Run Complete ===")
    print(f"Role:      {result.get('role')}")
    print(f"Location:  {result.get('location')}")
    print(f"Seniority: {result.get('seniority')}")
    print(f"Country:   {result.get('country_code')} ({result.get('currency')})")
    if result.get("run_notes"):
        print("Run notes:")
        for note in result["run_notes"]:
            print(f"  - {note}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments cleanly so --help exits before any API or env checks."""
    parser = argparse.ArgumentParser(
        description="Talent Market Scout Agent: turns a hiring request into an evidence-backed market brief."
    )
    parser.add_argument("--role", type=str, default=None, help="Target job role (e.g. 'Data Analyst').")
    parser.add_argument("--location", type=str, default=None, help="Target city, state, or country (e.g. 'Bangalore').")
    parser.add_argument("--thread-id", type=str, default=None, help="Optional LangGraph thread_id for checkpointing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the Talent Market Scout CLI and return an OS exit code."""
    args = parse_args(argv)

    try:
        settings = get_settings()
        _configure_logging(settings.SCOUT_LOG_LEVEL)

        raw_request = _resolve_raw_request(args.role, args.location)
        # Reject empty/whitespace input before entering the graph or spending an LLM call.
        if not raw_request or not raw_request.strip():
            print("Error: Hiring request cannot be empty.", file=sys.stderr)
            return 1

        thread_id = args.thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        graph = build_graph()

        result = graph.invoke(_initial_state(raw_request), config=config)

        # Handle LangGraph's human-in-the-loop pause and resume on the same thread_id.
        if "__interrupt__" in result and result["__interrupt__"]:
            questions = result["__interrupt__"][0].value
            print("\nClarification needed before searching:")
            for idx, question in enumerate(questions, start=1):
                print(f"  {idx}. {question}")
            answer = input("\nYour answer: ")
            result = graph.invoke(Command(resume=answer), config=config)

        _print_result(result)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 1
    except Exception as exc:
        # Never expose raw Python tracebacks to the user; log full details only at DEBUG level.
        logger.debug("Unhandled CLI error", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
