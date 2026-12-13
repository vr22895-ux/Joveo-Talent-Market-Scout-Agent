# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture

The agent is a 9-node LangGraph `StateGraph` backed by a typed `AgentState` (`TypedDict`) and two pure-Python conditional edges (`should_clarify`, `should_broaden`):

```text
START -> intake -> [should_clarify?]
                      |-- yes -> clarify -> apply_answers -> plan
                      '-- no  ----------------------------> plan
plan -> fetch -> filter_relevant -> [should_broaden?]
                                       |-- yes -> broaden -> fetch  (max 2x)
                                       '-- no  -> analyze -> brief -> END
```

**State design (`AgentState`):** Append-only audit logs (`run_notes`, `errors`) use `Annotated[list[str], operator.add]` so every node can append safely. Mutable collections (`postings`, `posting_tags`) use plain replacement so `fetch` (deduplication by job ID) and `filter_relevant` (incremental batch tagging of untagged IDs only) remain single-owner. Derived views—like relevant postings (`analytics.relevant`) and whether to broaden (`should_broaden`)—are computed on demand rather than stored so state never drifts out of sync.

**LLM vs. Python split:** Gemini handles language tasks only (parsing requests, drafting title variants, tagging relevance/skills in batches of 30, and writing `BriefNarrative` prose). Plain Python handles all arithmetic, quartiles, skill alias canonicalisation (`Postgres`/`PostgreSQL`), confidence thresholds (`>=30` High, `>=10` Medium, `<10` Low), outlook classification, and a regex number verifier (`verify_narrative_numbers`) that replaces any sentence containing an unsupplied figure with a deterministic template.

## 2. Human-in-the-Loop

When `intake` detects an ambiguous request (such as `"Engineer, Texas"`), it sets `needs_clarify=True` and stores 1–3 targeted questions in `clarify_questions`. `should_clarify` routes to `clarify`, which executes only:

```python
answers = interrupt(state["clarify_questions"])
return {"clarify_answers": answers}
```

In LangGraph, resuming an interrupt via `Command(resume=answer)` **re-executes the paused node from its first line**. Keeping `clarify` completely free of LLM calls ensures resuming never triggers duplicate API calls or regenerates different questions mid-pause. `MemorySaver` (configured with an explicit `JsonPlusSerializer` allowlist for our Pydantic models) holds state in-process by `thread_id`, and `apply_answers` runs afterward to merge the user's reply into `role`, `location`, and `seniority` (or log assumptions if the reply remains broad).

## 3. Failure Modes (Honest Assessment)

- **Demand-only hiring outlook:** Adzuna exposes job postings, not candidate supply. A `"Hard to fill"` label triggered by low posting volume cannot distinguish a genuinely scarce role from sparse Adzuna coverage in that region/niche.
- **Truncated descriptions & sparse disclosed pay:** Adzuna returns ~500-character snippets and omits or estimates many salaries (`4/51` disclosed in our Bangalore sample, `6/40` in Austin). Excluding predicted salaries keeps numbers honest (`Low` pay confidence) at the cost of smaller pay sample sizes.
- **Subtle LLM number reinterpretation:** Even when supplied exact figures, Gemini occasionally mislabels a supplied number (for example, interpreting `target_count=50` as *"50 matching the target title"* in Sample 1's demand slot) or references `"25"`/`"75"` percentile labels in `pay_text` (caught and replaced by `verify_narrative_numbers` in both samples).
- **Single-round clarify & in-memory checkpointing:** Users only get one clarification prompt per run, and `MemorySaver` loses paused threads if the CLI exits.
- **Heuristic hourly detection:** Inferring `"hourly"` when a salary is `<= 300` works for USD/GBP/INR/EUR full-time jobs but would misclassify unusual formats (e.g., daily contractor rates).

## 4. What's Next

1. **Plan-approval pause:** Add a second optional `interrupt()` after `plan` so a CSM can review or edit `title_variants` before spending Adzuna calls.
2. **Parallel batch tagging (`Send` API):** Fan out `filter_relevant` batches across concurrent workers via LangGraph's `Send` for faster execution on `200+` postings.
3. **Durable persistence & long-term memory:** Swap `MemorySaver` for `SqliteSaver` and add a LangGraph `Store` to remember recruiter preferences (default location, currency, seniority) across runs.
4. **Second job source & evals:** Add a complementary jobs API fallback to reduce single-provider gaps, plus LangSmith regression evaluations over real CSM briefs.
