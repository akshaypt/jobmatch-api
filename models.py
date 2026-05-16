"""
Pydantic models for JobMatch API — request and response schemas.
"""

from pydantic import BaseModel, Field
from typing import Literal


# ─── Request ──────────────────────────────────────────────────────────────────

class Preferences(BaseModel):
    work_mode: str = "Any"                  # Remote / Hybrid / Onsite / Any
    company_stage: list[str] = []           # ["Seed", "Series A-B"]
    role_type: list[str] = []               # ["IC", "Team Lead"]
    preferred_location: str = ""
    open_to_relocation: bool = False
    current_ctc: str = ""                   # free text e.g. "32 LPA" or "$120k"
    expected_ctc: str = ""
    notice_period: str = ""                 # "Immediate", "30 days" etc.
    career_goal: str = ""                   # 1-2 year goal, free text
    long_term_goal: str = ""               # 5-year vision, free text
    leadership_aspiration: str = "Open to either"


class JobMeta(BaseModel):
    platform:       str | None = None   # linkedin, indeed, greenhouse, etc.
    posted_text:    str | None = None   # raw string e.g. "Posted 3 days ago"
    days_ago:       int | None = None   # parsed integer days since posting
    applicants:     str | None = None   # "early" | "low" | "medium" | "high" | "very_high"
    applicants_text:str | None = None   # raw string e.g. "Over 200 applicants"
    url:            str | None = None
    title:          str | None = None


class AnalyzeRequest(BaseModel):
    jd_text: str = Field(..., min_length=50,  description="Full job description text")
    cv_text: str = Field(..., min_length=100, description="Full CV / resume text")
    preferences: Preferences = Field(default_factory=Preferences)
    job_meta: JobMeta | None = None


# ─── Response ─────────────────────────────────────────────────────────────────

class Dimension(BaseModel):
    name: str
    score: int = Field(..., ge=0, le=100)
    weight: int                             # percentage weight in composite
    confidence: Literal["high", "medium", "low"]
    explanation: str


class PredictiveScore(BaseModel):
    score: int = Field(..., ge=0, le=100)
    label: str                              # qualitative descriptor
    explanation: str


class Predictive(BaseModel):
    shortlist_probability: PredictiveScore
    career_direction_fit: PredictiveScore


class Strength(BaseModel):
    name: str
    body: str


class Gap(BaseModel):
    name: str
    severity: Literal["critical", "significant", "minor"]
    type: Literal["hard", "soft"]
    body: str
    closeability: Literal["Not Closeable", "Long-term", "Medium-term", "Short-term"]


class Recommendation(BaseModel):
    label: Literal[
        "Apply with Confidence",
        "Apply with Awareness",
        "Borderline — Your Call",
        "Strong Mismatch — Reconsider",
    ]
    body: str
    prepare: list[str] = []                 # talking points to address in interview


class AnalyzeResponse(BaseModel):
    composite: int = Field(..., ge=0, le=100)
    composite_label: str                    # "Strong Match", "Good Match" etc.
    dimensions: list[Dimension]
    predictive: Predictive
    strengths: list[Strength]
    gaps: list[Gap]
    recommendation: Recommendation
    jd_flags: list[str] = []               # quality flags on the JD itself
