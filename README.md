# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API** that turns a hiring request (like `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief a Customer Success Manager can hand directly to a client.

## What It Does

1. **Parses & checks ambiguity (`intake`):** Extracts role, location, optional seniority/remote flag, and Adzuna country code. Derives local currency in Python (`COUNTRY_CURRENCY`).
2. **Pauses for clarification (`clarify` → `apply_answers`):** If the request is ambiguous (e.g., `"Engineer, Texas"`), the graph pauses via `interrupt()`, shows 1–3 targeted questions, and resumes on the same `thread_id` with `Command(resume=...)`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip the pause.
3. **Plans & gathers postings (`plan` → `fetch`):** Drafts a `SearchPlan` (1–5 title variants), binds a 2-argument `@tool` (`fetch_adzuna_postings(query, page)`) to Gemini, locks location/country/date window/page size in Python, checks a `shelve` disk cache first, enforces per-run and lifetime API budgets, and deduplicates results.
4. **Filters & broadens (`filter_relevant` → `broaden`):** Tags untagged postings in batches of `30` (handling `> 200` postings cleanly). If fewer than `10` relevant postings are found, widens lookback dates by `50%`, drops strict seniority, and adds up to `2` title variants—at most twice (`BROADEN_MAX = 2`).
5. **Computes stats & writes a verified brief (`analyze` → `brief`):** Pure Python computes counts, employers, recency, annualised disclosed pay (median + middle 50%, excluding Adzuna-predicted salaries), canonicalised skills (`Postgres`/`PostgreSQL` merged, counted once per posting), confidence tags (`High` / `Medium` / `Low`), and hiring outlook. Gemini writes `BriefNarrative` prose only, every number is verified against supplied figures before output, and JSON + Markdown + Q&A transcripts are saved to `samples/`.

## Architecture

```mermaid
flowchart TD
    START([__start__]) --> intake
    intake --> should_clarify{needs_clarify?}
    should_clarify -- yes --> clarify
    should_clarify -- no --> plan
    clarify -->|Command resume| apply_answers
    apply_answers --> plan
    plan --> fetch
    fetch --> filter_relevant
    filter_relevant --> should_broaden{relevant < 10\nAND broaden_count < 2?}
    should_broaden -- yes --> broaden
    broaden --> fetch
    should_broaden -- no --> analyze
    analyze --> brief
    brief --> END([__end__])
```

- **LLM for language only:** parsing requests, drafting title variants, tagging relevance/skills, and phrasing brief sentences (`BriefNarrative`).
- **Python for all numbers and routing:** counts, medians, quartiles, skill deduplication, confidence thresholds (`>=30` High, `>=10` Medium, `<10` Low), hiring outlook, and verifying every number emitted by the LLM.

## Setup

```bash
git clone <your-repo-url>
cd "Talent Market Scout Agent -  Assessment"
python -m venv .venv
```

Activate the virtual environment (make sure `(.venv)` is active—especially if Conda `(base)` is active):

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1` *(or run `.\.venv\Scripts\python.exe` / `.\.venv\Scripts\pytest.exe` directly without activating)*
- **macOS / Linux:** `source .venv/bin/activate`

Install pinned dependencies and configure environment variables:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and fill in your credentials:
- `GEMINI_API_KEY` — Google AI Studio API key
- `GEMINI_MODEL` — Exact Gemini model name (required, no default, e.g. `gemini-2.5-flash`)
- `ADZUNA_APP_ID` & `ADZUNA_APP_KEY` — Adzuna developer credentials

## How to Run

See CLI options:

```bash
python main.py --help
```

**1. Clear request (runs straight through without pausing):**

```bash
python main.py --role "Data Analyst" --location "Bangalore"
```

**2. Ambiguous request (pauses with 1–3 questions, then resumes on the same `thread_id`):**

```bash
python main.py --role "Engineer" --location "Texas"
```

When prompted, enter a one-line reply such as `Software Engineer in Austin, Texas, Senior`.

**3. Interactive mode (no flags):**

```bash
python main.py
```

Saved sample outputs in `samples/`:
- Clear sample: [data-analyst-bangalore-2026-12-13.md](samples/data-analyst-bangalore-2026-12-13.md) ([JSON](samples/data-analyst-bangalore-2026-12-13.json))
- Clarified sample: [software-engineer-austin-texas-2026-12-13.md](samples/software-engineer-austin-texas-2026-12-13.md) ([JSON](samples/software-engineer-austin-texas-2026-12-13.json), [Q&A](samples/software-engineer-austin-texas-2026-12-13-qa.txt))

## Running Tests (Offline, Zero Live API Calls)

All unit and end-to-end graph tests run completely offline using fixture-seeded `DiskCache` (`tests/fixtures/*.json`) and mocked LLMs (`tests/conftest.py` blocks live `requests.get`):

```bash
pytest -v
```

## Call Budget & Disk Cache

Adzuna's free tier allows very few API calls (~25 total). To prevent accidental quota burn:
- **`DiskCache` (`shelve` under `.cache/adzuna/`):** Keyed by normalised `(query, location, country, page, max_days_old, results_per_page)` so repeated searches hit disk while broadened searches (`max_days_old` 30 → 45 → 67) never read stale narrower responses.
- **`CallBudget`:** Enforces `LIVE_CALL_CAP` (default `5` per run) and `LIVE_CALL_TOTAL_LIMIT` (default `17` persisted on disk, reserving ~8 calls for live evaluation). If either cap is reached, fetching stops cleanly and finishes the brief with collected data.
- **Tunable outlook thresholds (`.env`):** `COMPETITIVE_EMPLOYER_THRESHOLD` (default `10`) and `COMPETITIVE_RECENCY_SHARE` (default `0.3`).

## Known Limitations

- **Single clarify round:** The graph clarifies at most once per run; vague replies are logged as explicit assumptions in `run_notes`.
- **In-process checkpointing:** `MemorySaver` supports pause/resume within one running process; cross-process resume would require `SqliteSaver`.
- **No currency conversion:** Salaries are reported strictly in the posting country's local currency (`COUNTRY_CURRENCY`).
- **Demand-only hiring outlook:** Adzuna provides job-ad demand, not candidate supply; few matching postings can indicate either a niche role or thin job-board coverage.
- **Truncated Adzuna descriptions:** The free Adzuna API returns short snippets rather than full job descriptions, so skills mentioned later in an ad may be missed.
- **Predicted salaries excluded:** Adzuna-estimated pay (`salary_is_predicted="1"`) is excluded from salary statistics; percentiles (`p25`, `median`, `p75`) require at least 4 disclosed non-predicted salaries.
- **LLM skill-tagging variance:** `filter_relevant` relies on Gemini to extract raw skills before Python alias merging (`SKILL_ALIASES`), so minor omissions or grouping differences are possible.
