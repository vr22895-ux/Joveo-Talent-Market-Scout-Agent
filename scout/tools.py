"""Factory for the LangChain Adzuna search tool bound to the current SearchPlan."""

from langchain_core.tools import tool
import requests

from scout.config import Settings, get_settings
from scout.schemas import SearchPlan
from scout.sources import adzuna
from scout.sources.cache import CallBudget, DiskCache


def make_fetch_tool(
    plan: SearchPlan,
    cache: DiskCache,
    budget: CallBudget,
    settings: Settings | None = None,
):
    """Build a fetch tool whose location, country, date range, and page size come from Python, not the LLM."""

    # response_format="content_and_artifact" keeps large JSON payloads out of the LLM context window:
    # the model only sees the short summary string, while Python reads raw dicts from ToolMessage.artifact.
    @tool(response_format="content_and_artifact")
    def fetch_adzuna_postings(query: str, page: int) -> tuple[str, list[dict]]:
        """Search Adzuna for postings matching a job-title query on a specific result page (1-indexed)."""
        key = cache.cache_key(
            query=query,
            location=plan.location,
            country=plan.country_code,
            page=page,
            max_days_old=plan.date_range_days,
            results_per_page=plan.results_per_page,
        )
        raw = cache.get(key)
        if raw is None:
            if not budget.try_spend():
                return f"call limit reached ({budget.reason})", []
            cfg = settings or get_settings()
            app_id, app_key = cfg.require_adzuna()
            try:
                raw = adzuna.search(
                    query=query,
                    location=plan.location,
                    country=plan.country_code,
                    page=page,
                    max_days_old=plan.date_range_days,
                    results_per_page=plan.results_per_page,
                    app_id=app_id,
                    app_key=app_key,
                )
            except (requests.RequestException, ValueError) as exc:
                # Never cache failed calls; return an empty artifact so the graph can degrade gracefully.
                return f"Adzuna API error for '{query}' page {page}: {exc}", []
            cache.set(key, raw)

        return f"{len(raw)} postings for '{query}' page {page}", raw

    return fetch_adzuna_postings
