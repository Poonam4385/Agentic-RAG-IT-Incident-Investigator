"""Root-cause analysis output models for incident investigation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RCAStatus = Literal["insufficient_evidence", "evidence_found", "failed", "partial"]
RCAHypothesisStatus = Literal["supported", "plausible", "rejected", "inconclusive"]


class RCAFinding(BaseModel):
    """A single root-cause finding grounded in evidence and tied to its sources."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    root_cause: str = Field(min_length=1)
    affected_services: list[str] = Field(default_factory=list)
    contributing_factors: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_explanation: str = Field(min_length=1)
    causal_reasoning: str = Field(min_length=1)


class RCATimelineEvent(BaseModel):
    """A single incident event in chronological order with source attribution."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    timestamp: datetime | None = None
    service: str | None = None
    source: str = Field(min_length=1)
    description: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    event_type: str = Field(min_length=1)


class RCAHypothesis(BaseModel):
    """A supported or speculative alternate explanation."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    status: RCAHypothesisStatus


class RCAResult(BaseModel):
    """Typed RCA output keyed to evidence-backed findings and uncertainty."""

    model_config = ConfigDict(extra="forbid")

    status: RCAStatus
    incident_summary: str = Field(min_length=1)
    primary_finding: RCAFinding | None = None
    alternative_hypotheses: list[RCAHypothesis] = Field(default_factory=list)
    timeline: list[RCATimelineEvent] = Field(default_factory=list)
    verified_facts: list[str] = Field(default_factory=list)
    hypotheses: list[RCAHypothesis] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    unresolved_conflicts: list[str] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0.0, le=1.0)
    confidence_explanation: str = Field(min_length=1)
    analysis_summary: str = Field(min_length=1)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_primary_finding(self) -> "RCAResult":
        if self.status != "insufficient_evidence" and self.primary_finding is None:
            raise ValueError("primary_finding is required when status is not insufficient_evidence.")
        if self.status == "insufficient_evidence" and self.primary_finding is not None:
            raise ValueError("insufficient_evidence results must not include a fabricated primary finding.")
        return self


__all__ = [
    "RCAFinding",
    "RCAHypothesis",
    "RCAHypothesisStatus",
    "RCAResult",
    "RCATimelineEvent",
    "RCAStatus",
]
