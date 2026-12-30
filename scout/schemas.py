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
    location_alternates: list[str] = Field(default_factory=list, description="0-3 alternate spellings/older names of the location (e.g. 'Gurugram' -> 'Gurgaon').")
    region_query: str = Field(default="", description="The state/region that contains the location (e.g. 'Karnataka' for Bangalore). Empty if the location is already a state, region or country.")
    max_days_old: int = Field(default=15, description="Ignored: Python fixes the window.")
    target_postings: int = Field(default=0, description="Ignored.")
    notes: str = ""


class PostingExtraction(BaseModel):
    id: str
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools/technologies named in the text. Max 12.")
    years_min: Optional[int] = Field(default=None, description="Minimum years of experience the text asks for; null if not stated.")
    years_max: Optional[int] = Field(default=None, description="Maximum years of experience stated; null if not stated.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unspecified"] = "unspecified"
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]

class TitleVerdict(BaseModel):
    i: int = Field(description="The number of the title, copied from the input.")
    verdict: Literal["same", "adjacent", "unrelated"]


class TitleRelevance(BaseModel):
    items: list[TitleVerdict]


class EmployerMerge(BaseModel):
    groups: list[list[int]] = Field(default_factory=list,
                                    description="Groups of numbers whose names are clearly the SAME employer. Omit names that stand alone.")


class BroadenPlan(BaseModel):
    extra_titles: list[str] = Field(default_factory=list, description="2-4 more spellings, word orders or abbreviations of the SAME job title.")

class JobAdDraft(BaseModel):
    about_role: str = Field(description="2-3 sentences describing the role. No company name, no numbers.")
    responsibilities: list[str] = Field(default_factory=list, description="5-6 short bullets of typical day-to-day work, each starting with a verb.")
    nice_to_have: list[str] = Field(default_factory=list, description="2-3 optional extras. No numbers.")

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
    experience_ask: str = ""
    sample_jd: str = ""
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
    partial: bool = False
    coverage: float = 0.0


class SourcePosting(BaseModel):
    title: str
    company: str
    url: str
    created: str = ""


class Headline(BaseModel):
    postings: int
    employers: int
    recent_7d_share: float = 0.0
    window_days: int = 15
    pay_n: int = 0
    pay_disclosure_rate: float = 0.0
    pay_median: Optional[float] = None
    pay_p25: Optional[float] = None
    pay_p75: Optional[float] = None
    pay_min: Optional[float] = None
    pay_max: Optional[float] = None
    currency: str = ""
    market_total: int = 0
    fetched: int = 0
    fetch_coverage: float = 0.0


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float


class ExperienceBand(BaseModel):
    band: str
    postings: int
    share: float


class DroppedTitle(BaseModel):
    title: str
    count: int
    verdict: str

class EmployerStat(BaseModel):
    employer: str
    postings: int
    share: float

class MarketBrief(BaseModel):
    role: str
    location: str
    country: str
    summary: str
    headline: Optional[Headline] = None
    skills: list[SkillStat] = Field(default_factory=list)
    experience: list[ExperienceBand] = Field(default_factory=list)
    top_employers: list[EmployerStat] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    dropped_titles: list[DroppedTitle] = Field(default_factory=list)
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    sources: dict[str, SourcePosting] = Field(default_factory=dict, description="posting id -> posting, for evidence tracing")
    attribution: str = "Job data: The Adzuna API (https://www.adzuna.com)"
