"""Pure-Python analytics helpers: filtering, market stats, skills, confidence, outlook, and verification."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import re
import statistics
from typing import Iterable, Literal

from scout.config import (
    BROADEN_MAX,
    HOURS_PER_YEAR,
    MIN_POSTINGS_HIGH,
    MIN_POSTINGS_MED,
    Settings,
    TARGET_COUNT,
    get_settings,
)
from scout.schemas import AnalysisResult, JobPosting, PostingTag, SkillCount

# Canonical skill lookup (>= 20 entries) so spelling variants merge before counting.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "sql": "SQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "tableau": "Tableau",
    "snowflake": "Snowflake",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "docker": "Docker",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
}

_NUMBER_TOKEN_RE = re.compile(
    r"(?:[$₹£€]\s*)?\d[\d,]*(?:\.\d+)?(?:\s*%|\s*lpa)?",
    flags=re.IGNORECASE,
)


def relevant(
    postings: list[JobPosting],
    posting_tags: dict[str, PostingTag],
) -> list[JobPosting]:
    """Return only postings tagged is_relevant=True.

    Derived on demand instead of stored in AgentState so broaden loops never leave
    postings and relevant_postings out of sync.
    """
    return [
        posting
        for posting in postings
        if posting.id in posting_tags and posting_tags[posting.id].is_relevant
    ]


def normalise_salary(posting: JobPosting) -> float | None:
    """Return annualised midpoint salary for disclosed, non-predicted pay; else None."""
    # Predicted pay is Adzuna's estimate rather than employer disclosure, so exclude it.
    if posting.salary_is_predicted:
        return None

    if posting.salary_min is not None and posting.salary_max is not None:
        amount = (posting.salary_min + posting.salary_max) / 2.0
    elif posting.salary_min is not None:
        amount = float(posting.salary_min)
    elif posting.salary_max is not None:
        amount = float(posting.salary_max)
    else:
        return None

    if posting.salary_period == "hourly":
        amount *= HOURS_PER_YEAR
    return amount


def _to_utc(dt: datetime) -> datetime:
    """Ensure datetimes are timezone-aware UTC before subtracting."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_stats(
    relevant_postings: list[JobPosting],
    currency: str,
    now: datetime | None = None,
) -> AnalysisResult:
    """Compute demand, employer, recency, and salary statistics in pure Python."""
    total_relevant = len(relevant_postings)
    if total_relevant == 0:
        return AnalysisResult(
            total_relevant=0,
            distinct_employers=0,
            postings_with_salary=0,
            salary_median=None,
            salary_p25=None,
            salary_p75=None,
            salary_currency=currency,
            share_disclosing_pay=0.0,
            top_skills=[],
            top_employers=[],
            recency_7d=0,
            recency_30d=0,
            recency_7d_share=0.0,
        )

    employer_counts: Counter[str] = Counter()
    for posting in relevant_postings:
        if posting.company and posting.company.strip():
            employer_counts[posting.company.strip()] += 1

    top_employers = [
        name
        for name, _ in sorted(
            employer_counts.items(),
            key=lambda item: (-item[1], item[0].lower()),
        )[:5]
    ]

    ref_now = _to_utc(now or datetime.now(timezone.utc))
    recency_7d = 0
    recency_30d = 0
    for posting in relevant_postings:
        age = ref_now - _to_utc(posting.created)
        if age <= timedelta(days=7):
            recency_7d += 1
        if age <= timedelta(days=30):
            recency_30d += 1

    salaries = [
        sal
        for posting in relevant_postings
        if (sal := normalise_salary(posting)) is not None
    ]
    postings_with_salary = len(salaries)
    share_disclosing_pay = postings_with_salary / total_relevant

    # Require at least 4 disclosed pay points before reporting median/quartiles.
    if postings_with_salary >= 4:
        salary_median = float(statistics.median(salaries))
        quartiles = statistics.quantiles(salaries, n=4, method="inclusive")
        salary_p25 = float(quartiles[0])
        salary_p75 = float(quartiles[2])
    else:
        salary_median = None
        salary_p25 = None
        salary_p75 = None

    return AnalysisResult(
        total_relevant=total_relevant,
        distinct_employers=len(employer_counts),
        postings_with_salary=postings_with_salary,
        salary_median=salary_median,
        salary_p25=salary_p25,
        salary_p75=salary_p75,
        salary_currency=currency,
        share_disclosing_pay=share_disclosing_pay,
        top_skills=[],
        top_employers=top_employers,
        recency_7d=recency_7d,
        recency_30d=recency_30d,
        recency_7d_share=recency_7d / total_relevant,
    )


def canonicalise_skills(
    relevant_postings: list[JobPosting],
    posting_tags: dict[str, PostingTag],
    top_n: int = 10,
) -> list[SkillCount]:
    """Merge skill aliases and count each canonical skill at most once per posting."""
    counts: Counter[str] = Counter()
    aliases_seen: dict[str, set[str]] = defaultdict(set)

    for posting in relevant_postings:
        tag = posting_tags.get(posting.id)
        if tag is None:
            continue
        seen_in_posting: set[str] = set()
        for raw_skill in tag.skills:
            cleaned = raw_skill.strip()
            if not cleaned:
                continue
            canonical = SKILL_ALIASES.get(cleaned.lower(), cleaned)
            aliases_seen[canonical].add(cleaned)
            # Dedupe within each posting so repeating "Postgres" & "PostgreSQL" counts once.
            if canonical not in seen_in_posting:
                seen_in_posting.add(canonical)
                counts[canonical] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0].lower()))[:top_n]
    return [
        SkillCount(
            canonical_name=name,
            count=count,
            aliases_seen=sorted(aliases_seen[name]),
        )
        for name, count in ranked
    ]


def assign_confidence(n: int) -> Literal["High", "Medium", "Low"]:
    """Assign an evidence-based confidence tag from a slot's sample count N."""
    if n >= MIN_POSTINGS_HIGH:
        return "High"
    if n >= MIN_POSTINGS_MED:
        return "Medium"
    return "Low"


def decide_outlook(
    analysis: AnalysisResult,
    broaden_count: int,
    settings: Settings | None = None,
) -> Literal["Favourable", "Competitive", "Hard to fill"]:
    """Assign one hiring-outlook label from demand signals (no supply-side data)."""
    cfg = settings or get_settings()
    if broaden_count == BROADEN_MAX or analysis.total_relevant < 0.5 * TARGET_COUNT:
        return "Hard to fill"
    if (
        analysis.distinct_employers >= cfg.COMPETITIVE_EMPLOYER_THRESHOLD
        or analysis.recency_7d_share >= cfg.COMPETITIVE_RECENCY_SHARE
    ):
        return "Competitive"
    return "Favourable"


def verify_narrative_numbers(
    text: str,
    supplied_figures: Iterable[float | int],
) -> list[str]:
    """Return any numeric tokens in text that were not supplied in supplied_figures."""
    supplied = [float(x) for x in supplied_figures if x is not None]
    offending: list[str] = []

    for match in _NUMBER_TOKEN_RE.finditer(text):
        raw_token = match.group(0).strip()
        is_pct = raw_token.endswith("%")
        is_lpa = raw_token.lower().endswith("lpa")

        cleaned = re.sub(r"[$₹£€,%\s]|lpa", "", raw_token, flags=re.IGNORECASE)
        if not cleaned:
            continue
        value = float(cleaned)

        candidates = [value]
        if is_pct:
            candidates.append(value / 100.0)
        if is_lpa:
            candidates.append(value * 100_000.0)

        matched = False
        for cand in candidates:
            tol = 0.006 if is_pct else (1.0 if abs(cand) >= 100 else 1e-4)
            if any(abs(cand - sup) <= tol for sup in supplied):
                matched = True
                break

        if not matched:
            offending.append(raw_token)

    return offending
