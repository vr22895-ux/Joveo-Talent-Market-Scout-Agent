"""Brief node: builds verified MarketBrief (JSON + Markdown + Q&A) with template fallback."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
from typing import Any

from scout import analytics
from scout.config import TARGET_COUNT, currency_for_country
from scout.llm import get_llm, invoke_structured
from scout.prompts import BRIEF_PROMPT
from scout.schemas import AnalysisResult, BriefNarrative, Insight, MarketBrief
from scout.state import AgentState

logger = logging.getLogger(__name__)

SLOT_ORDER = ("demand", "pay", "skills", "employers", "recency")


def _slugify(value: str) -> str:
    """Turn role/location text into safe lowercase filenames."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "unknown"


def _format_salary_band(analysis: AnalysisResult) -> str | None:
    """Build the middle-50% salary band string from Python quartiles, or None if unavailable."""
    if analysis.salary_p25 is None or analysis.salary_p75 is None:
        return None
    return (
        f"{analysis.salary_currency} {analysis.salary_p25:,.0f} - "
        f"{analysis.salary_p75:,.0f} (median {analysis.salary_currency} {analysis.salary_median:,.0f})"
    )


def _slot_figures(
    analysis: AnalysisResult,
    target_count: int,
    broaden_count: int,
) -> dict[str, list[float | int]]:
    """Collect the exact numeric values supplied to Gemini for each slot so we can verify output."""
    demand_figs: list[float | int] = [analysis.total_relevant, target_count, broaden_count]

    pay_figs: list[float | int] = [analysis.postings_with_salary, analysis.share_disclosing_pay]
    if analysis.salary_median is not None:
        pay_figs.append(analysis.salary_median)
    if analysis.salary_p25 is not None:
        pay_figs.append(analysis.salary_p25)
    if analysis.salary_p75 is not None:
        pay_figs.append(analysis.salary_p75)

    skills_figs: list[float | int] = [analysis.total_relevant] + [
        s.count for s in analysis.top_skills[:5]
    ]
    employers_figs: list[float | int] = [analysis.total_relevant, analysis.distinct_employers]
    recency_figs: list[float | int] = [
        analysis.total_relevant,
        analysis.recency_7d,
        analysis.recency_30d,
        analysis.recency_7d_share,
        7,
        30,
    ]
    all_figs = demand_figs + pay_figs + skills_figs + employers_figs + recency_figs

    return {
        "demand": demand_figs,
        "pay": pay_figs,
        "skills": skills_figs,
        "employers": employers_figs,
        "recency": recency_figs,
        "all": all_figs,
    }


def _template_narrative(
    role: str,
    location: str,
    analysis: AnalysisResult,
    outlook: str,
    target_count: int,
    broaden_count: int,
) -> BriefNarrative:
    """Build deterministic prose entirely from AnalysisResult (zero-postings & fallback safe)."""
    if analysis.total_relevant == 0:
        return BriefNarrative(
            summary=(
                f"No relevant postings matched '{role}' in '{location}' after {broaden_count} broaden "
                "attempt(s). Supply-side data is unavailable, and zero matches may indicate a niche role "
                "or thin coverage on Adzuna."
            ),
            demand_text=(
                f"0 relevant postings were found (target {target_count}) after {broaden_count} broaden retry/retries."
            ),
            pay_text="No disclosed salary data is available.",
            skills_text="No skill frequencies are available because 0 relevant postings were found.",
            employers_text="0 distinct hiring employers were observed.",
            recency_text="0 postings were recorded within the last 7 or 30 days.",
            recommended_title=role or "Target Role",
            outlook_reason="Zero relevant postings matched after broadening; expect a niche search or thin job-board data.",
        )

    top_skill_names = ", ".join(s.canonical_name for s in analysis.top_skills[:5]) or "none clearly listed"
    top_emp_names = ", ".join(analysis.top_employers[:5]) or "unspecified employers"

    if analysis.postings_with_salary == 0:
        pay_text = "No disclosed salary data is available among non-predicted postings."
    elif analysis.salary_median is None:
        pay_text = (
            f"{analysis.postings_with_salary} posting(s) ({analysis.share_disclosing_pay * 100:.0f}%) "
            f"disclosed non-predicted pay in {analysis.salary_currency}; fewer than 4 points, so percentiles are unavailable."
        )
    else:
        pay_text = (
            f"{analysis.postings_with_salary} postings ({analysis.share_disclosing_pay * 100:.0f}%) "
            f"disclosed non-predicted pay in {analysis.salary_currency}, with a median of "
            f"{analysis.salary_currency} {analysis.salary_median:,.0f} and middle 50% from "
            f"{analysis.salary_currency} {analysis.salary_p25:,.0f} to {analysis.salary_currency} {analysis.salary_p75:,.0f}."
        )

    if outlook == "Hard to fill":
        outlook_reason = (
            f"Only {analysis.total_relevant} relevant postings found after {broaden_count} broaden "
            "retry/retries, suggesting a niche role or thin data."
        )
    elif outlook == "Competitive":
        outlook_reason = (
            f"{analysis.distinct_employers} distinct employers and "
            f"{analysis.recency_7d_share * 100:.0f}% posted in the last 7 days signal active competition."
        )
    else:
        outlook_reason = (
            f"{analysis.total_relevant} relevant postings across {analysis.distinct_employers} employers "
            "show steady demand without excessive competition."
        )

    return BriefNarrative(
        summary=(
            f"Found {analysis.total_relevant} relevant postings for {role} in {location} across "
            f"{analysis.distinct_employers} employers. "
            f"The market outlook is {outlook}, with top skills including {top_skill_names}."
        ),
        demand_text=(
            f"Collected {analysis.total_relevant} relevant postings against a target of {target_count} "
            f"with {broaden_count} broaden retry/retries."
        ),
        pay_text=pay_text,
        skills_text=f"Top requested skills across {analysis.total_relevant} postings: {top_skill_names}.",
        employers_text=f"{analysis.distinct_employers} distinct employers hiring, led by {top_emp_names}.",
        recency_text=(
            f"{analysis.recency_7d} postings ({analysis.recency_7d_share * 100:.0f}%) appeared in the last 7 days "
            f"and {analysis.recency_30d} in the last 30 days."
        ),
        recommended_title=role or "Target Role",
        outlook_reason=outlook_reason,
    )


def _render_markdown(brief: MarketBrief) -> str:
    """Render a clean client-ready Markdown version of MarketBrief."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"*Generated:* {brief.generated_at.strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook}** — {brief.hiring_outlook_reason}",
        "",
        "## Market Insights",
    ]
    for ins in brief.insights:
        lines.append(
            f"- **{ins.slot.capitalize()}** (`{ins.confidence}` confidence, N={ins.posting_count}): {ins.text}"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommended_title}",
            f"- **Salary Band:** {brief.recommended_salary_band or 'No disclosed salary band available'}",
            f"- **Top Skills to Lead With:** {', '.join(brief.top_skills) if brief.top_skills else 'None identified'}",
            "",
            "## Run Notes & Limitations",
        ]
    )
    for note in brief.run_notes:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def _render_qa(state: AgentState) -> str:
    """Format the clarifying questions and user reply for the samples/ transcript."""
    questions = state.get("clarify_questions", [])
    answers = state.get("clarify_answers")
    lines = [f"Raw request: {state.get('raw_request', '')}"]
    if not questions:
        lines.append("Clarifying questions: None (request was clear).")
    else:
        lines.append("Clarifying questions:")
        for idx, q in enumerate(questions, start=1):
            lines.append(f"  {idx}. {q}")
        lines.append(f"User answer: {answers if answers is not None else '(none)'}")
    lines.append("")
    return "\n".join(lines)


def run_brief(
    state: AgentState,
    llm: Any = None,
    samples_dir: str | Path = "samples",
) -> dict[str, Any]:
    """Assemble verified MarketBrief, render JSON/Markdown/Q&A to samples/, and return paths."""
    logger.info("Running node: brief")

    role = state.get("role", "").strip() or state.get("raw_request", "").strip()
    location = state.get("location", "").strip() or "Unspecified"
    country_code = (state.get("country_code") or "us").strip().lower()
    currency = state.get("currency") or currency_for_country(country_code)
    broaden_count = int(state.get("broaden_count", 0))
    plan = state.get("search_plan")
    target_count = plan.target_count if plan is not None else TARGET_COUNT

    analysis = state.get("analysis")
    if analysis is None:
        analysis = analytics.compute_stats([], currency=currency)

    outlook = analytics.decide_outlook(analysis, broaden_count)
    template = _template_narrative(role, location, analysis, outlook, target_count, broaden_count)
    slot_figs = _slot_figures(analysis, target_count, broaden_count)

    brief_notes: list[str] = []
    errors: list[str] = []

    if analysis.total_relevant == 0:
        narrative = template
        brief_notes.append("Zero relevant postings remained; built deterministic template brief with Low confidence.")
    else:
        client = llm or get_llm()
        top_skills_text = ", ".join(
            f"{s.canonical_name} ({s.count})" for s in analysis.top_skills[:5]
        ) or "none"
        messages = BRIEF_PROMPT.format_messages(
            role=role,
            location=location,
            hiring_outlook=outlook,
            total_relevant=analysis.total_relevant,
            target_count=target_count,
            broaden_count=broaden_count,
            postings_with_salary=analysis.postings_with_salary,
            share_pct=f"{analysis.share_disclosing_pay * 100:.0f}%",
            currency=analysis.salary_currency,
            salary_median=(
                f"{analysis.salary_median:,.0f}" if analysis.salary_median is not None else "unavailable"
            ),
            salary_p25=f"{analysis.salary_p25:,.0f}" if analysis.salary_p25 is not None else "unavailable",
            salary_p75=f"{analysis.salary_p75:,.0f}" if analysis.salary_p75 is not None else "unavailable",
            top_skills_text=top_skills_text,
            distinct_employers=analysis.distinct_employers,
            top_employers=", ".join(analysis.top_employers) or "none",
            recency_7d=analysis.recency_7d,
            recency_30d=analysis.recency_30d,
            recency_7d_pct=f"{analysis.recency_7d_share * 100:.0f}%",
        )
        try:
            # No retry on BriefNarrative: fall back immediately to deterministic template on error.
            narrative = invoke_structured(client, BriefNarrative, messages, max_retries=0)
        except Exception as exc:
            narrative = template
            errors.append(f"BriefNarrative LLM call failed ({exc}); used template brief.")
            brief_notes.append("Brief fell back to deterministic template due to LLM failure/timeout.")

    # Verify every text field from the LLM against supplied numbers; replace offending fields.
    verified_fields: dict[str, str] = {}
    field_to_figures = {
        "summary": slot_figs["all"],
        "demand_text": slot_figs["demand"],
        "pay_text": slot_figs["pay"],
        "skills_text": slot_figs["skills"],
        "employers_text": slot_figs["employers"],
        "recency_text": slot_figs["recency"],
        "outlook_reason": slot_figs["all"],
    }
    for field_name, figs in field_to_figures.items():
        text_val = getattr(narrative, field_name)
        offending = analytics.verify_narrative_numbers(text_val, figs)
        if offending:
            verified_fields[field_name] = getattr(template, field_name)
            brief_notes.append(
                f"Number verifier replaced '{field_name}' due to unsupplied token(s): {offending}."
            )
        else:
            verified_fields[field_name] = text_val

    slot_counts = {
        "demand": analysis.total_relevant,
        "pay": analysis.postings_with_salary,
        "skills": analysis.total_relevant,
        "employers": analysis.total_relevant,
        "recency": analysis.total_relevant,
    }
    insights = [
        Insight(
            slot=slot,  # type: ignore[arg-type]
            text=verified_fields[f"{slot}_text"],
            confidence=analytics.assign_confidence(slot_counts[slot]),
            posting_count=slot_counts[slot],
        )
        for slot in SLOT_ORDER
    ]

    honest_notes = [
        "Limitation: supply-side candidate data is unavailable; outlook reflects job-ad demand only, "
        "and few matching postings may mean a niche role or thin board data.",
        "Data scope: Adzuna provides truncated description snippets; predicted salaries are excluded from pay stats.",
    ]
    all_run_notes = list(state.get("run_notes", [])) + brief_notes + honest_notes

    now = datetime.now(timezone.utc)
    brief = MarketBrief(
        role=role,
        location=location,
        generated_at=now,
        summary=verified_fields["summary"],
        insights=insights,
        recommended_title=narrative.recommended_title.strip() or role,
        recommended_salary_band=_format_salary_band(analysis),
        top_skills=[s.canonical_name for s in analysis.top_skills[:5]],
        hiring_outlook=outlook,
        hiring_outlook_reason=verified_fields["outlook_reason"],
        run_notes=all_run_notes,
    )

    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_slugify(role)}-{_slugify(location)}-{now.strftime('%Y-%m-%d')}"

    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    qa_path = out_dir / f"{stem}-qa.txt"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(brief), encoding="utf-8")
    qa_path.write_text(_render_qa(state), encoding="utf-8")

    result: dict[str, Any] = {
        "brief": brief,
        "brief_json_path": str(json_path),
        "brief_md_path": str(md_path),
        "run_notes": brief_notes + honest_notes,
    }
    if errors:
        result["errors"] = errors
    return result


def make_brief_node(llm: Any = None, samples_dir: str | Path = "samples"):
    """Return a LangGraph node callable bound to optional test dependencies."""

    def brief_node(state: AgentState) -> dict[str, Any]:
        return run_brief(state, llm=llm, samples_dir=samples_dir)

    return brief_node
