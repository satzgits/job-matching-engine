"""Pydantic schemas for the LLM's output.

The model is asked for JSON. Free text cannot be used: the code needs
`score` and `reason` as real fields. These classes are the contract, and
anything that does not fit is rejected rather than guessed at.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Match(BaseModel):
    job_id: int = Field(..., description="id of a job FROM THE PROMPT")
    score: int = Field(..., ge=0, le=100, description="0-100 fit score")
    reason: str = Field(..., min_length=10, max_length=400)

    @field_validator("reason")
    @classmethod
    def _tidy(cls, v: str) -> str:
        return " ".join(v.split())


class NearMiss(BaseModel):
    """A strong candidate the model deliberately rejected, and why.

    Showing the rejections is the point: a job board tells you what it
    found, not what it ruled out on your behalf.
    """

    job_id: int
    reason: str = Field(..., min_length=10, max_length=300)


class RerankResponse(BaseModel):
    """What the LLM must return. Extra keys are ignored, missing keys fail."""

    matches: list[Match] = Field(default_factory=list)
    rejected: list[NearMiss] = Field(default_factory=list)


class SearchResult(BaseModel):
    """What the API returns for one job. `verified` is the honest bit.

    verified=False means the LLM was unreachable or returned something
    unusable, and this is Stage 1 vector order only.
    """

    job_id: int
    title: str
    company: str
    location: str
    url: str
    source: str
    similarity: float
    score: int | None = None
    reason: str | None = None
    verified: bool = True
    # Where vector similarity alone placed this job, and how far the LLM
    # moved it. This is the two-stage architecture made visible per result.
    vector_rank: int | None = None
    rank_delta: int | None = None
    # The same role is often posted once per city. Those rows are collapsed
    # into this one before re-ranking; the other cities are kept here
    # rather than discarded, so nothing is hidden from the reader.
    other_locations: list[str] = Field(default_factory=list)
