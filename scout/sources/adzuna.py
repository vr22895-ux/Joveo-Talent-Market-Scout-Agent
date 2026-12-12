"""Thin Adzuna Jobs API HTTP client with bounded exponential-backoff retries."""

import time
from typing import Any

import requests

ADZUNA_SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
DEFAULT_TIMEOUT_SECONDS = 10
MAX_RETRIES = 2

# Live Adzuna API observations (verified on Bangalore 'in' and Texas 'us' fixtures):
# - Real max page size: results_per_page=50 succeeded (returned 50 items per call).
# - Top-level response includes 'count' (total hits, e.g. 213 / 27290), 'mean', and 'results'.
# - salary_is_predicted is returned as string '0' or '1' (NOT bool! bool('0') is True, so parse explicitly).
# - Salaries observed in 'in' and 'us' are annual figures; salary_min/salary_max keys are omitted when undisclosed.
# - company and location are nested dicts with 'display_name'; job link is 'redirect_url'; description is a snippet.


def search(
    query: str,
    location: str,
    country: str,
    page: int,
    max_days_old: int,
    results_per_page: int,
    app_id: str,
    app_key: str,
) -> list[dict[str, Any]]:
    """Fetch one page of raw job postings from Adzuna; retries transient errors up to 2 times."""
    url = ADZUNA_SEARCH_URL.format(country=country.strip().lower(), page=page)
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "max_days_old": max_days_old,
        "results_per_page": results_per_page,
    }
    headers = {"Accept": "application/json"}

    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )
            # Do not retry auth or bad-request errors (4xx except 429) so we never waste quota.
            if 400 <= response.status_code < 500 and response.status_code != 429:
                response.raise_for_status()
            response.raise_for_status()
            payload = response.json()
            results = payload.get("results", [])
            return results if isinstance(results, list) else []
        except requests.HTTPError as exc:
            last_exc = exc
            status = exc.response.status_code if exc.response is not None else None
            if status is not None and 400 <= status < 500 and status != 429:
                raise
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc

        if attempt < MAX_RETRIES:
            # Exponential backoff (1s, 2s) before retrying transient rate limits or timeouts.
            time.sleep(2**attempt)

    assert last_exc is not None
    raise last_exc
