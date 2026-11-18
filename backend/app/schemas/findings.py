"""Structured observations, root cause hypotheses, recommendations, and gaps."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.evidence import EvidenceClassification, EvidenceSourceType


RecommendationPriority = Literal["low", "medium", "high", "critical"]


class AgentObservation(BaseModel):
    """An agent's concise observation with links to supporting evidence."""

    model_config = ConfigDict(extra="forbid")

    observation_id: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    source_type: EvidenceSourceType | None = None
    evidence_classification: EvidenceClassification | None = None


class RootCauseFinding(BaseModel):
    """A probable cause hypothesis supported or contradicted by evidence."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(min_length=1)
    probable_cause: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    alternative_causes: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """An advisory action; this model never performs infrastructure changes."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(min_length=1)
    action: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    priority: RecommendationPriority
    expected_outcome: str = Field(min_length=1)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    risk_or_caution: str | None = None
    advisory_only: Literal[True] = True


class EvidenceGap(BaseModel):
    """An explicit missing-data or uncertainty statement."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    missing_sources: list[EvidenceSourceType] = Field(default_factory=list)
    impact: str | None = None
