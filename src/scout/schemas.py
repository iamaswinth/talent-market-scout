"""Pydantic models.

Two kinds live here:
* LLM output schemas (ClarityAssessment, SearchPlan, BatchExtraction, BriefDraft): what the
  model must return through structured output. Field descriptions are part of the prompt.
* The final MarketBrief: assembled in code from the LLM's draft plus numbers computed in
  Python, so every number in it traces back to real postings.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CountryCode = Literal[
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it",
    "mx", "nl", "nz", "pl", "sg", "us", "za",
]
Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- input


class HiringRequest(BaseModel):
    """What the user asks for. Only role and location are required."""

    role: str
    location: str
    seniority: str | None = None
    work_mode: Literal["remote", "onsite", "hybrid"] | None = None
    currency: str | None = None
    notes: str | None = None

    @field_validator("role", "location")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be empty")
        return v

    @field_validator("currency")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.strip().upper() or None if v else None


# ---------------------------------------------------------------- step 2: clarify


class ClarifyingQuestion(BaseModel):
    id: str = Field(description="Short snake_case id, e.g. 'engineering_discipline'.")
    question: str = Field(description="One targeted question, answerable in a few words.")
    options: list[str] = Field(
        default_factory=list,
        description="2-4 likely answers to offer as quick picks. Empty if free text fits better.",
    )


class ClarityAssessment(BaseModel):
    """The model's judgement on whether the request is specific enough to search."""

    is_clear: bool = Field(
        description="True only if the role maps to one job family AND the location maps to a "
        "searchable place in a single Adzuna country."
    )
    ambiguities: list[str] = Field(
        default_factory=list, description="What is ambiguous, one short phrase each. Empty if clear."
    )
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="1-3 questions that resolve the ambiguities. Empty if is_clear is true.",
        max_length=3,
    )
    resolved_role: str = Field(description="Best concrete job title given everything known so far.")
    resolved_location: str = Field(
        description="Best searchable location string (city, region or state) given everything known."
    )
    country: CountryCode = Field(description="Adzuna country code for the location.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions you had to make to resolve role/location. Empty if none.",
    )


# ---------------------------------------------------------------- step 3: plan + fetch


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="1-5 job titles employers actually use for this role, most common first.",
        min_length=1,
        max_length=5,
    )
    where: str = Field(description="Location string to send to the jobs API.")
    country: CountryCode
    max_days_old: int = Field(ge=1, le=90, description="Only postings from the last N days.")
    target_postings: int = Field(ge=10, le=600, description="How many relevant postings we aim for.")
    rationale: str = Field(description="One sentence on why this plan fits the request.")


# ---------------------------------------------------------------- step 4: analyse


class PostingExtraction(BaseModel):
    posting_id: str
    is_relevant: bool = Field(
        description="True if this posting is genuinely for the requested role (same job family "
        "and roughly the same seniority band if one was requested)."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete skills, tools or qualifications explicitly mentioned in the posting "
        "text. Do not infer skills that are not written. Max 12.",
        max_length=12,
    )


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


# ---------------------------------------------------------------- step 5: brief


class InsightDraft(BaseModel):
    statement: str = Field(description="One finding, written for a client. Quote numbers exactly as in the facts.")
    fact_ids: list[str] = Field(
        min_length=1, description="IDs of the facts this finding is based on, e.g. ['F3', 'F7']."
    )


class OutlookDraft(BaseModel):
    rating: OutlookRating
    reason: str = Field(description="One line, citing the signals that drove the rating.")


class BriefDraft(BaseModel):
    """What the model writes. Numbers are NOT generated here: code fills them in."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=1, max_length=7)
    recommended_title: str = Field(description="Job title to advertise under, ideally one employers already use.")
    outlook: OutlookDraft


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    postings_count: int = Field(description="Postings behind this insight (smallest evidence base among its facts).")
    fact_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float
    high: float
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    salary_band_converted: SalaryBand | None = None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    searches: list[dict]
    postings_fetched: int
    postings_after_dedupe: int
    postings_analysed: int
    postings_relevant: int
    fetch_retries_used: int
    assumptions: list[str]
    errors: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    country: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_stats: dict
    facts: list[dict]
    run_notes: RunNotes
