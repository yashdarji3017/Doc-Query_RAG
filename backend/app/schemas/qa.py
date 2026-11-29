"""Pydantic request and response schemas for Q&A and Health endpoints."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    """Validated request body for POST /ask."""

    question: str = Field(..., description="User question about the indexed documentation")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question must not be blank or whitespace-only.")
        return stripped


class SourceItem(BaseModel):
    """Citation object returned for a supported answer."""

    page_title: str
    canonical_url: str
    section: str
    section_url: str


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    answer: str
    refused: bool
    sources: list[SourceItem]


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    index_ready: bool
    collection: str | None
    chunk_count: int


class ClaimCitation(BaseModel):
    """One answer sentence with mandatory, server-checked supporting evidence."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    quote: str = Field(min_length=1)


class GroundedModelOutput(BaseModel):
    """Structured JSON schema required from Gemini."""

    model_config = ConfigDict(extra="forbid", strict=True)
    supported: bool
    answer: str = ""
    claims: list[ClaimCitation] = Field(default_factory=list)
    verbatim_code_evidence_ids: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class SourceCitation:
    """Server-resolved citation metadata returned by the API."""

    page_title: str
    canonical_url: str
    section: str
    section_url: str


@dataclass(frozen=True)
class GeneratedAnswer:
    """Validated answer or refusal with server-resolved sources."""

    answer: str
    refused: bool
    sources: list[SourceCitation]
