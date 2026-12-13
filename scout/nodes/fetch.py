"""Fetch node: lets Gemini drive bounded tool calls against Adzuna/cache, then cleans and dedupes."""

import logging
from typing import Any, Literal

from langchain_core.messages import ToolMessage

from scout.config import ADZUNA_PAGE_SIZE, MAX_TOOL_ROUNDS, Settings, TARGET_COUNT, get_settings
from scout.llm import get_llm
from scout.prompts import FETCH_PROMPT
from scout.schemas import JobPosting, SearchPlan
from scout.sources.cache import CallBudget, DiskCache
from scout.state import AgentState
from scout.tools import make_fetch_tool

logger = logging.getLogger(__name__)


def _parse_predicted(value: Any) -> bool:
    """Parse Adzuna's '0'/'1' string flag safely (bool('0') would wrongly evaluate to True)."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _infer_salary_period(
    raw: dict[str, Any],
    salary_min: float | None,
    salary_max: float | None,
) -> Literal["annual", "hourly", "unknown"]:
    """Determine whether a posting's disclosed salary is annual, hourly, or unknown."""
    explicit = str(raw.get("salary_period") or "").strip().lower()
    if explicit in {"annual", "hourly"}:
        return explicit  # type: ignore[return-value]

    ref = salary_min if salary_min is not None else salary_max
    if ref is None or ref <= 0:
        return "unknown"
    # Hourly rates in job ads sit far below any annual full-time salary across supported markets.
    if ref <= 300:
        return "hourly"
    if ref >= 1000:
        return "annual"
    return "unknown"


def _extract_display_name(field: Any) -> str | None:
    """Read Adzuna's nested {'display_name': ...} objects cleanly."""
    if isinstance(field, dict):
        name = field.get("display_name")
        return str(name).strip() if name else None
    if isinstance(field, str) and field.strip():
        return field.strip()
    return None


def _to_job_posting(raw: dict[str, Any]) -> JobPosting:
    """Normalise one raw Adzuna dict into a validated JobPosting."""
    job_id = str(raw["id"]).strip()
    title = str(raw["title"]).strip()
    if not job_id or not title:
        raise ValueError("Posting missing required id or title.")

    url = str(raw.get("redirect_url") or raw.get("url") or "").strip()
    if not url:
        raise ValueError(f"Posting {job_id} missing redirect_url.")

    sal_min_raw = raw.get("salary_min")
    sal_max_raw = raw.get("salary_max")
    salary_min = float(sal_min_raw) if sal_min_raw is not None else None
    salary_max = float(sal_max_raw) if sal_max_raw is not None else None

    return JobPosting(
        id=job_id,
        title=title,
        company=_extract_display_name(raw.get("company")),
        location=_extract_display_name(raw.get("location")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=_parse_predicted(raw.get("salary_is_predicted", "0")),
        salary_period=_infer_salary_period(raw, salary_min, salary_max),
        description=str(raw.get("description") or ""),
        created=raw["created"],
        url=url,
    )


def run_fetch(
    state: AgentState,
    llm: Any = None,
    cache: DiskCache | None = None,
    budget: CallBudget | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run bounded tool-calling rounds with Gemini and return deduplicated JobPosting objects."""
    logger.info("Running node: fetch")

    cfg = settings or get_settings()
    plan = state.get("search_plan")
    if plan is None:
        role = state.get("role", "").strip() or "Engineer"
        plan = SearchPlan(
            title_variants=[role],
            location=state.get("location", "").strip(),
            country_code=(state.get("country_code") or "us").strip().lower(),
            date_range_days=30,
            results_per_page=ADZUNA_PAGE_SIZE,
            target_count=TARGET_COUNT,
        )

    disk_cache = cache or DiskCache()
    call_budget = budget or CallBudget(
        run_cap=cfg.LIVE_CALL_CAP,
        total_limit=cfg.LIVE_CALL_TOTAL_LIMIT,
    )
    fetch_tool = make_fetch_tool(plan, disk_cache, call_budget, settings=cfg)

    client = llm or get_llm(cfg)
    model_with_tools = client.bind_tools([fetch_tool])
    messages: list[Any] = FETCH_PROMPT.format_messages(
        title_variants=plan.title_variants,
        location=plan.location,
        country_code=plan.country_code,
        target_count=plan.target_count,
        max_rounds=MAX_TOOL_ROUNDS,
    )

    raw_records: list[dict[str, Any]] = []
    notes: list[str] = []
    errors: list[str] = []
    seen_limit_notes: set[str] = set()

    for round_idx in range(MAX_TOOL_ROUNDS):
        try:
            ai_msg = model_with_tools.invoke(messages)
        except Exception as exc:
            errors.append(f"fetch LLM error on round {round_idx + 1}: {exc}")
            # On first-round LLM failure, run one deterministic fallback call so data is still gathered.
            if round_idx == 0 and plan.title_variants:
                fallback_msg = fetch_tool.invoke(
                    {
                        "name": fetch_tool.name,
                        "args": {"query": plan.title_variants[0], "page": 1},
                        "id": "fallback_call_1",
                        "type": "tool_call",
                    }
                )
                raw_records.extend(getattr(fallback_msg, "artifact", None) or [])
                summary = str(getattr(fallback_msg, "content", ""))
                if "call limit reached" in summary and summary not in seen_limit_notes:
                    seen_limit_notes.add(summary)
                    notes.append(f"Fetch stopped early: {summary}.")
            break

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            break

        messages.append(ai_msg)
        limit_hit = False

        for idx, tc in enumerate(tool_calls):
            call_id = tc.get("id") or f"call_{round_idx}_{idx}"
            call_payload = {
                "name": fetch_tool.name,
                "args": tc.get("args", {}),
                "id": call_id,
                "type": "tool_call",
            }
            try:
                tool_msg = fetch_tool.invoke(call_payload)
            except Exception as exc:
                err_text = f"Tool execution error for args={tc.get('args')}: {exc}"
                errors.append(err_text)
                messages.append(ToolMessage(content=err_text, tool_call_id=call_id, name=fetch_tool.name))
                continue

            artifact = getattr(tool_msg, "artifact", None) or []
            raw_records.extend(artifact)

            summary = str(tool_msg.content)
            if "call limit reached" in summary:
                limit_hit = True
                if summary not in seen_limit_notes:
                    seen_limit_notes.add(summary)
                    notes.append(f"Fetch stopped early: {summary}.")
            elif "Adzuna API error" in summary:
                errors.append(summary)

            # Pass only the short text summary back to Gemini, keeping raw JSON out of the prompt.
            messages.append(ToolMessage(content=summary, tool_call_id=call_id, name=fetch_tool.name))

        if limit_hit:
            break

    existing = state.get("postings", [])
    by_id: dict[str, JobPosting] = {posting.id: posting for posting in existing}
    added_count = 0

    for raw in raw_records:
        try:
            posting = _to_job_posting(raw)
        except Exception as exc:
            bad_id = raw.get("id", "unknown") if isinstance(raw, dict) else "non-dict"
            errors.append(f"Skipped malformed posting ({bad_id}): {exc}")
            continue
        if posting.id not in by_id:
            by_id[posting.id] = posting
            added_count += 1

    merged = list(by_id.values())
    notes.append(f"Fetch collected {added_count} new unique postings (total in state: {len(merged)}).")

    result: dict[str, Any] = {
        "postings": merged,
        "run_notes": notes,
    }
    if errors:
        result["errors"] = errors
    return result


def make_fetch_node(
    llm: Any = None,
    cache: DiskCache | None = None,
    budget: CallBudget | None = None,
):
    """Return a LangGraph node callable bound to optional test dependencies."""

    def fetch_node(state: AgentState) -> dict[str, Any]:
        return run_fetch(state, llm=llm, cache=cache, budget=budget)

    return fetch_node
