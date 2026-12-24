"""Pydantic models.

Two groups:
 1. LLM-facing schemas (kept simple: no dict fields) -> used with with_structured_output().
 2. The final MarketBrief that Python assembles (so numbers never come from free text).
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- LLM-facing
class RequestAssessment(BaseModel):
    """The model's reading of the hiring request."""
    is_clear: bool = Field(description="True only if role AND location are specific enough to search.")
    role: str = Field(description="Cleaned job title, e.g. 'Data Analyst'. Empty if unknown.")
    location: str = Field(description="City or region as written, e.g. 'Bangalore'. Empty if unknown.")
    country_code: str = Field(description="Adzuna country code (e.g. us, in, gb). Empty if unknown.")
    seniority: str = Field(default="", description="junior/mid/senior/lead or empty.")
    work_mode: Literal["any", "remote", "hybrid", "onsite"] = "any"
    questions: list[str] = Field(default_factory=list, description="1-3 short clarifying questions if not clear, else empty.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made when proceeding.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job-title variants to search, most important first.")
    location_query: str = Field(description="Location string to pass to the jobs API.")
    location_alternates: list[str] = Field(default_factory=list, description="0-3 alternate spellings/older names of the location that job sites may use (e.g. 'Gurugram' -> 'Gurgaon').")
    max_days_old: int = Field(description="Only postings newer than this many days (e.g. 30).")
    target_postings: int = Field(description="Desired number of relevant postings (e.g. 60-120).")
    notes: str = ""


class PostingExtraction(BaseModel):
    id: str
    relevant: bool = Field(description="Is this really the requested role (not a different job)?")
    skills: list[str] = Field(description="Concrete skills/tools/technologies named in the text. Max 12.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unspecified"] = "unspecified"
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class OutlookAssessment(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="ONE sentence justifying the label using the provided signals.")
    drivers: list[str] = Field(description="Signal keys (from the provided panel) that drove the call.")
    caveats: list[str] = Field(default_factory=list)


class NarrativeDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market. Use ONLY numbers given to you.")
    suggested_title: str = Field(description="Best job title to advertise (max 6 words).")
    lead_skills: list[str] = Field(description="3-6 skills to lead the job description with; must come from the provided skill list.")


# ---------------------------------------------------------------- Final brief
Confidence = Literal["High", "Medium", "Low"]


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    n_postings: int
    metric: str = ""
    evidence_ids: list[str] = Field(default_factory=list, description="Posting IDs behind this insight (capped).")


class SalaryBand(BaseModel):
    low: float
    high: float
    median: float
    currency: str
    period: str
    based_on_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: str = ""
    top_skills: list[str]


class DriverValue(BaseModel):
    signal: str
    value: float | str | None


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    drivers: list[DriverValue] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    confidence: Confidence
    confidence_reasons: list[str] = Field(default_factory=list)
    baseline_label: str = Field(description="Label from the rule-based cross-check.")
    basis: str = "Based on job-posting evidence only (demand side). Candidate supply was not measured."


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    postings_found: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    broaden_retries_used: int = 0
    api_calls: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)


class SourcePosting(BaseModel):
    title: str
    company: str
    url: str
    created: str = ""


class MarketBrief(BaseModel):
    role: str
    location: str
    country: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    sources: dict[str, SourcePosting] = Field(default_factory=dict, description="posting id -> posting, for evidence tracing")
    attribution: str = "Job data: The Adzuna API (https://www.adzuna.com)"
