"""Offline unit tests for the brief node (slots, confidence, outlook, verifier, fallbacks, files)."""

from pathlib import Path

from scout.nodes.brief import run_brief
from scout.schemas import AnalysisResult, BriefNarrative, SearchPlan, SkillCount


def _analysis(
    *,
    total: int = 35,
    employers: int = 12,
    sal_count: int = 8,
    median: float | None = 1_200_000.0,
    p25: float | None = 900_000.0,
    p75: float | None = 1_500_000.0,
) -> AnalysisResult:
    return AnalysisResult(
        total_relevant=total,
        distinct_employers=employers,
        postings_with_salary=sal_count,
        salary_median=median,
        salary_p25=p25,
        salary_p75=p75,
        salary_currency="INR",
        share_disclosing_pay=(sal_count / total) if total else 0.0,
        top_skills=[
            SkillCount(canonical_name="SQL", count=28, aliases_seen=["SQL"]),
            SkillCount(canonical_name="Python", count=24, aliases_seen=["Python"]),
        ],
        top_employers=["Acme", "Beta"],
        recency_7d=12 if total else 0,
        recency_30d=total,
        recency_7d_share=(12 / total) if total else 0.0,
    )


def _state(analysis: AnalysisResult, broaden_count: int = 0) -> dict:
    return {
        "raw_request": "Data Analyst, Bangalore",
        "role": "Data Analyst",
        "location": "Bangalore",
        "country_code": "in",
        "currency": "INR",
        "clarify_questions": [],
        "clarify_answers": None,
        "broaden_count": broaden_count,
        "search_plan": SearchPlan(
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            date_range_days=30,
            results_per_page=50,
            target_count=50,
        ),
        "analysis": analysis,
        "run_notes": [],
        "errors": [],
    }


def test_brief_five_slots_pay_n_confidence_outlook_and_files(tmp_path, make_mock_llm):
    mock_llm = make_mock_llm(
        BriefNarrative(
            summary="Found 35 postings across 12 employers.",
            demand_text="35 postings collected against a target of 50.",
            pay_text="8 postings disclosed INR salaries with median INR 1,200,000.",
            skills_text="SQL appeared in 28 postings and Python in 24.",
            employers_text="12 distinct employers are hiring.",
            recency_text="12 postings arrived in the last 7 days.",
            recommended_title="Data Analyst",
            outlook_reason="12 employers competing for candidates.",
        )
    )

    out = run_brief(_state(_analysis()), llm=mock_llm, samples_dir=tmp_path)
    brief = out["brief"]

    assert [ins.slot for ins in brief.insights] == ["demand", "pay", "skills", "employers", "recency"]
    by_slot = {ins.slot: ins for ins in brief.insights}

    assert by_slot["demand"].posting_count == 35 and by_slot["demand"].confidence == "High"
    # Pay slot uses postings_with_salary (8 -> Low), even though total_relevant is 35 (High).
    assert by_slot["pay"].posting_count == 8 and by_slot["pay"].confidence == "Low"
    assert brief.hiring_outlook == "Competitive"
    assert "900,000" in (brief.recommended_salary_band or "")
    assert Path(out["brief_json_path"]).exists()
    assert Path(out["brief_md_path"]).exists()


def test_brief_falls_back_to_template_on_llm_failure_with_no_retry(tmp_path):
    class BrokenLLM:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, inp):
            self.calls += 1
            raise TimeoutError("30s timeout")

    broken = BrokenLLM()
    out = run_brief(_state(_analysis()), llm=broken, samples_dir=tmp_path)

    assert broken.calls == 1  # No retry on BriefNarrative!
    assert out["brief"].hiring_outlook == "Competitive"
    assert any("template" in note.lower() for note in out["run_notes"])
    assert len(out["errors"]) == 1


def test_brief_number_verifier_replaces_unsupplied_sentence(tmp_path, make_mock_llm):
    mock_llm = make_mock_llm(
        BriefNarrative(
            summary="Found 35 postings.",
            demand_text="999 postings found!",  # hallucinated number -> must be replaced
            pay_text="8 postings disclosed pay.",
            skills_text="SQL appeared in 28 postings.",
            employers_text="12 employers hiring.",
            recency_text="12 postings in the last 7 days.",
            recommended_title="Data Analyst",
            outlook_reason="12 employers competing.",
        )
    )

    out = run_brief(_state(_analysis()), llm=mock_llm, samples_dir=tmp_path)
    demand = out["brief"].insights[0]

    assert "999" not in demand.text
    assert "35" in demand.text
    assert any("verifier replaced" in note.lower() for note in out["run_notes"])


def test_brief_omits_salary_band_without_disclosed_pay(tmp_path, make_mock_llm):
    mock_llm = make_mock_llm(
        BriefNarrative(
            summary="Found 35 postings.",
            demand_text="35 postings collected.",
            pay_text="No disclosed salary data is available.",
            skills_text="SQL appeared in 28 postings.",
            employers_text="12 employers hiring.",
            recency_text="12 postings in the last 7 days.",
            recommended_title="Data Analyst",
            outlook_reason="12 employers competing.",
        )
    )

    out = run_brief(
        _state(_analysis(sal_count=0, median=None, p25=None, p75=None)),
        llm=mock_llm,
        samples_dir=tmp_path,
    )

    assert out["brief"].recommended_salary_band is None
    assert "no disclosed salary" in out["brief"].insights[1].text.lower()


def test_brief_handles_zero_postings_without_calling_llm(tmp_path, make_mock_llm):
    mock_llm = make_mock_llm()  # empty -> raises if called!
    out = run_brief(
        _state(_analysis(total=0, employers=0, sal_count=0, median=None, p25=None, p75=None), broaden_count=2),
        llm=mock_llm,
        samples_dir=tmp_path,
    )

    assert mock_llm.calls == []
    assert out["brief"].hiring_outlook == "Hard to fill"
    assert all(ins.confidence == "Low" and ins.posting_count == 0 for ins in out["brief"].insights)
