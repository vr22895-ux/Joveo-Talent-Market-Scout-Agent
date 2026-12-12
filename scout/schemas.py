"""Pydantic boundary schemas for LLM outputs, Adzuna postings, analytics, and the final brief."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class IntakeResult(BaseModel):
    """Structured output returned by the intake LLM call."""

    role: str = Field(description="Target job role extracted or inferred from the request.")
    location: str = Field(description="Target city, state, or country for the search.")
    seniority: str | None = Field(
        default=None,
        description="Optional seniority level (e.g., Junior, Senior, Lead) if stated.",
    )
    remote: bool | None = Field(
        default=None,
        description="Whether remote work was requested; None if unspecified.",
    )
    country_code: str = Field(
        description="Two-letter lowercase Adzuna country code derived from location (e.g., 'in', 'us', 'gb').",
    )
    needs_clarify: bool = Field(
        description="True when the role or location is too ambiguous to search reliably.",
    )
    clarify_questions: list[str] = Field(
        default_factory=list,
        description="0 to 3 targeted clarifying questions when needs_clarify is True.",
    )


class SearchPlan(BaseModel):
    """Search parameters drafted before fetching postings from Adzuna."""

    title_variants: list[str] = Field(
        description="1 to 5 job-title query variants to search on Adzuna.",
    )
    location: str = Field(description="Normalised location string sent to Adzuna.")
    country_code: str = Field(description="Two-letter lowercase Adzuna country code.")
    # Python widens this on broaden retries; radius is avoided because state-level searches have no single point.
    date_range_days: int = Field(default=30, description="Lookback window in days.")
    results_per_page: int = Field(
        default=50,
        description="Page size overwritten from config ADZUNA_PAGE_SIZE so the model cannot exceed API limits.",
    )
    target_count: int = Field(default=50, description="Target number of postings to gather.")


class JobPosting(BaseModel):
    """Normalised job posting mapped from a raw Adzuna API record."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    # Adzuna estimates some salaries; we flag and exclude them so stats reflect disclosed pay only.
    salary_is_predicted: bool = False
    salary_period: Literal["annual", "hourly", "unknown"] = "unknown"
    # Adzuna free API returns truncated snippets rather than full descriptions.
    description: str = ""
    created: datetime
    url: str


class PostingTag(BaseModel):
    """LLM relevance judgment and raw skill list for one job posting."""

    id: str = Field(description="Exact JobPosting.id being tagged.")
    is_relevant: bool = Field(description="True if this posting matches the requested role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Raw skill strings mentioned in the posting; canonicalised later in Python.",
    )


class BriefNarrative(BaseModel):
    """LLM-written prose only; all numbers, tags, and outlook labels are computed in Python."""

    summary: str = Field(description="2-3 sentence market summary grounded strictly in supplied figures.")
    demand_text: str = Field(description="One concise insight sentence for the demand slot.")
    pay_text: str = Field(description="One concise insight sentence for the pay slot.")
    skills_text: str = Field(description="One concise insight sentence for the skills slot.")
    employers_text: str = Field(description="One concise insight sentence for the employers slot.")
    recency_text: str = Field(description="One concise insight sentence for the recency slot.")
    recommended_title: str = Field(description="Suggested job title for the client's job description.")
    outlook_reason: str = Field(description="One-line reason supporting the Python-assigned hiring outlook.")


class SkillCount(BaseModel):
    """Aggregated skill frequency computed in Python after alias canonicalisation."""

    canonical_name: str
    count: int
    aliases_seen: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Deterministic market statistics computed in Python from relevant postings."""

    total_relevant: int
    distinct_employers: int
    # Tracks disclosed, non-predicted pay entries separately because pay N often differs from total N.
    postings_with_salary: int
    salary_median: float | None = None
    salary_p25: float | None = None
    salary_p75: float | None = None
    salary_currency: str
    share_disclosing_pay: float
    top_skills: list[SkillCount] = Field(default_factory=list)
    top_employers: list[str] = Field(default_factory=list)
    recency_7d: int
    recency_30d: int
    recency_7d_share: float


class Insight(BaseModel):
    """One fixed insight slot combining LLM prose with Python-assigned N and confidence."""

    slot: Literal["demand", "pay", "skills", "employers", "recency"]
    text: str
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int


class MarketBrief(BaseModel):
    """Final client-ready talent market brief serialised to JSON and Markdown."""

    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommended_title: str
    recommended_salary_band: str | None = None
    top_skills: list[str] = Field(default_factory=list)
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    run_notes: list[str] = Field(default_factory=list)
