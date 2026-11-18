"""Validated, advisory recommendations derived from root-cause findings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

RecommendationCategory = Literal["corrective", "preventive", "diagnostic"]
RecommendationPriority = Literal["critical", "high", "medium", "low"]
RecommendationUrgency = Literal[
    "immediate", "within_24_hours", "planned", "informational"
]
ImplementationRisk = Literal["low", "medium", "high"]
ImplementationEffort = Literal["low", "medium", "high", "unknown"]
RecommendationResultStatus = Literal[
    "completed", "partial", "skipped", "insufficient_evidence", "failed"
]


class Recommendation(BaseModel):
    """A human-reviewed action proposal; this model cannot execute changes."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    category: RecommendationCategory
    priority: RecommendationPriority
    priority_rationale: str = Field(min_length=1)
    urgency: RecommendationUrgency
    rationale: str = Field(min_length=1)
    contradiction_explanation: str | None = None
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    related_finding_ids: list[str] = Field(default_factory=list)
    affected_services: list[str] = Field(default_factory=list)
    expected_impact: str = Field(min_length=1)
    implementation_risk: ImplementationRisk
    implementation_effort: ImplementationEffort
    prerequisites: list[str] = Field(default_factory=list)
    verification_steps: list[str] = Field(min_length=1)
    rollback_considerations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human_approval: bool
    advisory_only: Literal[True] = True

    @model_validator(mode="after")
    def require_approval_for_high_risk(self) -> "Recommendation":
        action_text = " ".join(
            (self.title, self.description, self.rationale)
        ).lower()
        change_patterns = (
            r"\b(restart|reboot|terminate|scale|scaling|deploy|rollout|rollback)\b",
            r"\b(change|modify|update|increase|decrease|adjust|reconfigure)\b"
            r".{0,80}\b(configuration|config|setting|parameter|resource|database|connection pool)\b",
            r"\b(change|modify|update|increase|decrease|adjust|reconfigure)\b"
            r".{0,80}\b(production|prod)\b.{0,80}\b(configuration|config|setting|parameter|deployment)\b",
            r"\b(change|modify|update|increase|decrease|adjust|reconfigure)\b"
            r".{0,80}\b(configuration|config|setting|parameter)\b.{0,80}\b(production|prod|database)\b",
        )
        potentially_disruptive = any(
            re.search(pattern, action_text) for pattern in change_patterns
        )
        if (
            self.implementation_risk == "high"
            or self.category == "corrective"
            or potentially_disruptive
        ) and not self.requires_human_approval:
            raise ValueError(
                "Corrective, high-risk, or potentially disruptive recommendations require human approval."
            )
        if self.category == "corrective" and not self.rationale.strip():
            raise ValueError("Corrective recommendations require a defensible rationale.")
        return self


class RecommendationResult(BaseModel):
    """Recommendations and provenance for one validated RCA result."""

    model_config = ConfigDict(extra="forbid")

    status: RecommendationResultStatus
    incident_id: str | None = None
    recommendations: list[Recommendation] = Field(default_factory=list)
    corrective_action_count: int = Field(default=0, ge=0)
    preventive_action_count: int = Field(default=0, ge=0)
    diagnostic_action_count: int = Field(default=0, ge=0)
    overall_summary: str = Field(min_length=1)
    source_rca_finding_ids: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="before")
    @classmethod
    def fill_action_counts(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        prepared = dict(value)
        recommendations = prepared.get("recommendations", [])
        if not isinstance(recommendations, list):
            return prepared
        categories = {
            "corrective": "corrective_action_count",
            "preventive": "preventive_action_count",
            "diagnostic": "diagnostic_action_count",
        }
        for category, field in categories.items():
            prepared.setdefault(
                field,
                sum(
                    item.get("category") == category
                    if isinstance(item, Mapping)
                    else getattr(item, "category", None) == category
                    for item in recommendations
                ),
            )
        return prepared

    @model_validator(mode="after")
    def validate_references_and_counts(self, info: ValidationInfo) -> "RecommendationResult":
        identifiers = [item.recommendation_id for item in self.recommendations]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("recommendation_id values must be unique within a result.")

        counts = {
            "corrective_action_count": sum(
                item.category == "corrective" for item in self.recommendations
            ),
            "preventive_action_count": sum(
                item.category == "preventive" for item in self.recommendations
            ),
            "diagnostic_action_count": sum(
                item.category == "diagnostic" for item in self.recommendations
            ),
        }
        for field, expected in counts.items():
            if getattr(self, field) != expected:
                raise ValueError(f"{field} must match the recommendation categories.")

        if self.status in {"skipped", "insufficient_evidence", "failed"} and self.recommendations:
            raise ValueError(f"{self.status} results cannot contain recommendations.")

        context = info.context or {}
        evidence_by_id = context.get("evidence_by_id")
        known_evidence_ids = (
            set(evidence_by_id) if isinstance(evidence_by_id, Mapping) else None
        )
        known_finding_ids = context.get("finding_ids")
        known_finding_ids = (
            set(known_finding_ids)
            if isinstance(known_finding_ids, (list, tuple, set, frozenset))
            else None
        )
        finding_evidence = context.get("finding_evidence")
        finding_evidence = (
            finding_evidence if isinstance(finding_evidence, Mapping) else None
        )

        for recommendation in self.recommendations:
            evidence_ids = set(recommendation.supporting_evidence_ids)
            finding_ids = set(recommendation.related_finding_ids)
            if not evidence_ids or not finding_ids:
                raise ValueError(
                    "Each recommendation must reference both evidence and an RCA finding."
                )
            if known_evidence_ids is not None and not evidence_ids <= known_evidence_ids:
                unknown = sorted(evidence_ids - known_evidence_ids)
                raise ValueError(f"Unknown evidence IDs: {unknown}")
            if known_finding_ids is not None and not finding_ids <= known_finding_ids:
                unknown = sorted(finding_ids - known_finding_ids)
                raise ValueError(f"Unknown RCA finding IDs: {unknown}")
            if finding_evidence is not None:
                supported_ids = set().union(
                    *(
                        set(finding_evidence.get(finding_id, []))
                        for finding_id in finding_ids
                    )
                )
                if not evidence_ids <= supported_ids:
                    raise ValueError(
                        "Recommendation evidence must support its related RCA finding."
                    )
            if known_evidence_ids is not None:
                current_ids = {
                    evidence_id
                    for evidence_id in evidence_ids
                    if self._is_current_evidence(
                        evidence_by_id.get(evidence_id)
                    )
                }
                if not current_ids:
                    raise ValueError(
                        "Recommendations must be grounded in current operational evidence."
                    )
            if recommendation.category == "corrective":
                if not finding_ids:
                    raise ValueError(
                        "Corrective recommendations must reference an RCA finding."
                    )

        if self.source_rca_finding_ids and known_finding_ids is not None:
            if not set(self.source_rca_finding_ids) <= known_finding_ids:
                raise ValueError("source_rca_finding_ids contains an unknown finding ID.")
        return self

    @staticmethod
    def _is_current_evidence(value: object) -> bool:
        if isinstance(value, Mapping):
            return value.get("evidence_classification") == "current"
        return getattr(value, "evidence_classification", None) == "current"


__all__ = [
    "ImplementationEffort",
    "ImplementationRisk",
    "Recommendation",
    "RecommendationCategory",
    "RecommendationPriority",
    "RecommendationResult",
    "RecommendationResultStatus",
    "RecommendationUrgency",
]
