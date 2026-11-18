"""Final structured report for an incident investigation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from app.schemas.evidence import EvidenceClassification, EvidenceSourceType
from app.schemas.findings import (
    AgentObservation,
    EvidenceGap,
    Recommendation as LegacyRecommendation,
    RootCauseFinding,
)
from app.schemas.rca import RCAFinding, RCAHypothesis
from app.schemas.recommendations import Recommendation as ActionRecommendation

InvestigationStatus = Literal[
    "pending",
    "in_progress",
    "success",
    "partial_success",
    "no_evidence",
    "completed",
    "partial",
    "failed",
]


class InvestigationReport(BaseModel):
    """Structured report; new sections extend the legacy report contract."""

    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str = "Incident Investigation Report"
    incident_id: str | None = None
    incident_summary: str = Field(min_length=1)
    affected_service: str | None = None
    investigation_status: InvestigationStatus
    report_status: Literal[
        "completed", "partial", "insufficient_evidence", "failed"
    ] = "partial"
    executive_summary: ExecutiveSummary | None = None
    incident_overview: IncidentOverview | None = None
    timeline: list[ReportTimelineEvent] = Field(default_factory=list)
    timeline_limitation: str | None = None
    evidence_analysis: list[EvidenceSourceGroup] = Field(default_factory=list)
    root_cause_analysis: ReportRootCauseAnalysis | None = None
    recommendation_sections: ReportRecommendationSections | None = None
    unresolved_issues: list[str] = Field(default_factory=list)
    conclusion: ReportConclusion | None = None
    evidence_references: list[ReportEvidenceReference] = Field(default_factory=list)
    investigation_metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
    observations: list[AgentObservation] = Field(default_factory=list)
    historical_findings: list[RootCauseFinding] = Field(default_factory=list)
    current_findings: list[RootCauseFinding] = Field(default_factory=list)
    root_cause: RootCauseFinding | None = None
    recommendations: list[LegacyRecommendation] = Field(default_factory=list)
    evidence_gaps: list[EvidenceGap] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_report_references(self, info: ValidationInfo) -> "InvestigationReport":
        context = info.context if isinstance(info.context, Mapping) else {}
        evidence_index_supplied = "evidence_by_id" in context
        finding_index_supplied = "finding_ids" in context
        recommendation_index_supplied = "recommendation_ids" in context
        evidence_by_id = context.get("evidence_by_id", {})
        if not isinstance(evidence_by_id, Mapping):
            evidence_by_id = {}
        evidence_ids = {
            item.evidence_id for item in self.evidence_references
        }
        if len(evidence_ids) != len(self.evidence_references):
            raise ValueError("evidence_references must not contain duplicate evidence IDs.")

        known_findings = set(context.get("finding_ids", []))
        known_recommendations = set(context.get("recommendation_ids", []))
        if not finding_index_supplied and not known_findings:
            known_findings = {
                item.finding_id for item in self.root_cause_analysis.findings
            } if self.root_cause_analysis else set()
        if (
            not recommendation_index_supplied
            and not known_recommendations
            and self.recommendation_sections is not None
        ):
            known_recommendations = {
                item.recommendation_id
                for item in self.recommendation_sections.all_recommendations()
            }

        for event in self.timeline:
            if not set(event.evidence_ids) <= evidence_ids:
                raise ValueError("Timeline references evidence absent from evidence_references.")
        dated_events = [event for event in self.timeline if event.timestamp is not None]
        for earlier, later in zip(dated_events, dated_events[1:]):
            try:
                is_out_of_order = later.timestamp < earlier.timestamp
            except TypeError as exc:
                raise ValueError(
                    "Timeline timestamps must use compatible timezone information."
                ) from exc
            if is_out_of_order:
                raise ValueError("Timeline events must be in chronological order.")
        if self.executive_summary is not None:
            if not set(self.executive_summary.source_evidence_ids) <= evidence_ids:
                raise ValueError("Executive summary references unknown evidence.")
            if (finding_index_supplied or known_findings) and not set(
                self.executive_summary.source_finding_ids
            ) <= known_findings:
                raise ValueError("Executive summary references an unknown finding.")
            if (recommendation_index_supplied or known_recommendations) and not set(
                self.executive_summary.source_recommendation_ids
            ) <= known_recommendations:
                raise ValueError("Executive summary references an unknown recommendation.")
        if self.conclusion is not None:
            if not set(self.conclusion.source_evidence_ids) <= evidence_ids:
                raise ValueError("Conclusion references unknown evidence.")
            if (finding_index_supplied or known_findings) and not set(
                self.conclusion.source_finding_ids
            ) <= known_findings:
                raise ValueError("Conclusion references an unknown finding.")
            if (recommendation_index_supplied or known_recommendations) and not set(
                self.conclusion.source_recommendation_ids
            ) <= known_recommendations:
                raise ValueError("Conclusion references an unknown recommendation.")
        for group in self.evidence_analysis:
            if not set(group.evidence_ids) <= evidence_ids:
                raise ValueError("Evidence analysis references an unknown evidence ID.")
        for reference in self.evidence_references:
            source_evidence = evidence_by_id.get(reference.evidence_id)
            if source_evidence is None and evidence_index_supplied:
                raise ValueError("Evidence reference is absent from investigation evidence.")
            if source_evidence is not None and (
                source_evidence.source_type != reference.source_type
                or source_evidence.evidence_classification
                != reference.source_classification
            ):
                raise ValueError("Evidence reference source attribution does not match.")
            if reference.associated_finding_ids and (
                finding_index_supplied or known_findings
            ):
                if not set(reference.associated_finding_ids) <= known_findings:
                    raise ValueError("Evidence reference contains an unknown finding ID.")
            if reference.associated_recommendation_ids and (
                recommendation_index_supplied or known_recommendations
            ):
                if not set(reference.associated_recommendation_ids) <= known_recommendations:
                    raise ValueError("Evidence reference contains an unknown recommendation ID.")
        if self.root_cause_analysis is not None:
            for finding in self.root_cause_analysis.findings:
                if (finding_index_supplied or known_findings) and finding.finding_id not in known_findings:
                    raise ValueError("Root-cause section contains an unknown finding ID.")
                references = set(finding.supporting_evidence_ids)
                references.update(finding.contradicting_evidence_ids)
                if not references <= evidence_ids:
                    raise ValueError("Root-cause finding references unknown evidence.")
                if (
                    finding.finding_id == self.root_cause_analysis.primary_finding_id
                    and not any(
                        evidence_reference.evidence_id in finding.supporting_evidence_ids
                        and evidence_reference.source_classification == "current"
                        for evidence_reference in self.evidence_references
                    )
                ):
                    raise ValueError(
                        "A primary root-cause finding must cite current operational evidence."
                    )
            for hypothesis in self.root_cause_analysis.alternative_hypotheses:
                references = set(hypothesis.supporting_evidence_ids)
                references.update(hypothesis.contradicting_evidence_ids)
                if not references <= evidence_ids:
                    raise ValueError("Alternative hypothesis references unknown evidence.")
        if self.recommendation_sections is not None:
            for recommendation in self.recommendation_sections.all_recommendations():
                if not set(recommendation.supporting_evidence_ids) <= evidence_ids:
                    raise ValueError("Recommendation references unknown evidence.")
                if recommendation.supporting_evidence_ids and not any(
                    reference.evidence_id in recommendation.supporting_evidence_ids
                    and reference.source_classification == "current"
                    for reference in self.evidence_references
                ):
                    raise ValueError(
                        "Recommendations must cite current operational evidence."
                    )
                if (finding_index_supplied or known_findings) and not set(recommendation.related_finding_ids) <= known_findings:
                    raise ValueError("Recommendation references an unknown RCA finding.")
                if (
                    recommendation_index_supplied or known_recommendations
                ) and recommendation.recommendation_id not in known_recommendations:
                    raise ValueError("Recommendation is not present in RecommendationResult.")
                if recommendation.related_finding_ids and (
                    finding_index_supplied or known_findings
                ):
                    if not set(recommendation.related_finding_ids) <= known_findings:
                        raise ValueError("Recommendation references an unknown RCA finding.")
        return self


class ExecutiveSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str | None = None
    incident_title: str
    severity: str | None = None
    affected_services: list[str] = Field(default_factory=list)
    incident_status: InvestigationStatus
    description: str
    outcome: str
    root_cause_summary: str | None = None
    operational_impact: str | None = None
    key_recommendation_ids: list[str] = Field(default_factory=list)
    source_evidence_ids: list[str] = Field(default_factory=list)
    source_finding_ids: list[str] = Field(default_factory=list)
    source_recommendation_ids: list[str] = Field(default_factory=list)


class IncidentOverview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str | None = None
    title: str
    description: str
    reported_symptoms: list[str] = Field(default_factory=list)
    affected_services: list[str] = Field(default_factory=list)
    environment: str | None = None
    severity: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    scope: list[str] = Field(default_factory=list)
    investigation_status: InvestigationStatus
    report_generated_at: datetime


class ReportTimelineEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    timestamp: datetime | None = None
    description: str
    service: str | None = None
    source: str
    evidence_ids: list[str] = Field(default_factory=list)
    event_type: str


class EvidenceSourceGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: EvidenceSourceType
    source_classification: EvidenceClassification
    evidence_ids: list[str] = Field(default_factory=list)
    affected_services: list[str] = Field(default_factory=list)
    observation_summaries: list[str] = Field(default_factory=list)
    confirmed_fact_ids: list[str] = Field(default_factory=list)
    hypothesis_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_classification(self) -> "EvidenceSourceGroup":
        expected = "historical" if self.source_type == "historical_rag" else "current"
        if self.source_classification != expected:
            raise ValueError(
                f"{self.source_type} evidence must be classified as {expected}."
            )
        return self


class ReportRootCauseAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    findings: list[RCAFinding] = Field(default_factory=list)
    primary_finding_id: str | None = None
    alternative_hypotheses: list[RCAHypothesis] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_explanation: str | None = None
    limitations: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_primary_finding(self) -> "ReportRootCauseAnalysis":
        if self.primary_finding_id is not None and self.primary_finding_id not in {
            finding.finding_id for finding in self.findings
        }:
            raise ValueError("primary_finding_id must reference a listed finding.")
        return self


class ReportRecommendationSections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corrective_actions: list[ActionRecommendation] = Field(default_factory=list)
    preventive_actions: list[ActionRecommendation] = Field(default_factory=list)
    diagnostic_actions: list[ActionRecommendation] = Field(default_factory=list)
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def recommendations_match_categories(self) -> "ReportRecommendationSections":
        if any(item.category != "corrective" for item in self.corrective_actions):
            raise ValueError("corrective_actions must contain corrective recommendations.")
        if any(item.category != "preventive" for item in self.preventive_actions):
            raise ValueError("preventive_actions must contain preventive recommendations.")
        if any(item.category != "diagnostic" for item in self.diagnostic_actions):
            raise ValueError("diagnostic_actions must contain diagnostic recommendations.")
        identifiers = [
            item.recommendation_id for item in self.all_recommendations()
        ]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Recommendation IDs must be unique within report sections.")
        return self

    def all_recommendations(self) -> list[ActionRecommendation]:
        return [
            *self.corrective_actions,
            *self.preventive_actions,
            *self.diagnostic_actions,
        ]


class ReportConclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: str
    root_cause_established: bool
    most_important_findings: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    remaining_uncertainty: list[str] = Field(default_factory=list)
    source_evidence_ids: list[str] = Field(default_factory=list)
    source_finding_ids: list[str] = Field(default_factory=list)
    source_recommendation_ids: list[str] = Field(default_factory=list)


class ReportEvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    source_type: EvidenceSourceType
    source_classification: EvidenceClassification
    source_name: str
    description: str
    observed_at: datetime | None = None
    service: str | None = None
    associated_finding_ids: list[str] = Field(default_factory=list)
    associated_recommendation_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_classification(self) -> "ReportEvidenceReference":
        expected = "historical" if self.source_type == "historical_rag" else "current"
        if self.source_classification != expected:
            raise ValueError(
                f"{self.source_type} evidence must be classified as {expected}."
            )
        return self


__all__ = [
    "EvidenceSourceGroup",
    "ExecutiveSummary",
    "IncidentOverview",
    "InvestigationReport",
    "ReportConclusion",
    "ReportEvidenceReference",
    "ReportRecommendationSections",
    "ReportRootCauseAnalysis",
    "ReportTimelineEvent",
]
