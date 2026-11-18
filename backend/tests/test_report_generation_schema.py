from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas import Evidence, InvestigationReport
from app.schemas.investigation_report import (
    EvidenceSourceGroup,
    ExecutiveSummary,
    ReportConclusion,
    ReportEvidenceReference,
    ReportRecommendationSections,
    ReportRootCauseAnalysis,
    ReportTimelineEvent,
)
from app.schemas.rca import RCAFinding
from app.schemas.recommendations import Recommendation as ActionRecommendation


def _report(*, validation_context=None, **updates):
    evidence = Evidence(
        evidence_id="log-1",
        source_type="application_logs",
        source_name="log-search",
        description="A current error was observed.",
    )
    fields = {
        "incident_id": "INC-1",
        "incident_summary": "An API error was reported.",
        "investigation_status": "partial_success",
        "evidence_references": [
            ReportEvidenceReference(
                evidence_id=evidence.evidence_id,
                source_type=evidence.source_type,
                source_classification=evidence.evidence_classification,
                source_name=evidence.source_name,
                description=evidence.description,
            )
        ],
        "evidence_analysis": [
            EvidenceSourceGroup(
                source_type="application_logs",
                source_classification="current",
                evidence_ids=["log-1"],
            )
        ],
        "executive_summary": ExecutiveSummary(
            incident_title="Investigation",
            incident_status="partial_success",
            description="A partial investigation.",
            outcome="No cause established.",
            source_evidence_ids=["log-1"],
        ),
        "conclusion": ReportConclusion(
            outcome="No cause established.",
            root_cause_established=False,
            source_evidence_ids=["log-1"],
        ),
    }
    fields.update(updates)
    context = {
        "evidence_by_id": {"log-1": evidence},
        "finding_ids": set(),
        "recommendation_ids": set(),
    }
    if validation_context:
        context.update(validation_context)
    return InvestigationReport.model_validate(
        fields,
        context=context,
    )


def test_report_contains_typed_summary_timeline_and_references():
    report = _report(
        timeline=[
            ReportTimelineEvent(
                event_id="event-1",
                timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                description="Error observed.",
                source="log-search",
                evidence_ids=["log-1"],
                event_type="observation",
            )
        ]
    )

    assert report.executive_summary.source_evidence_ids == ["log-1"]
    assert report.evidence_analysis[0].source_classification == "current"
    assert report.timeline[0].evidence_ids == ["log-1"]


def test_report_rejects_unknown_evidence_reference():
    with pytest.raises(ValidationError, match="unknown evidence"):
        _report(
            executive_summary=ExecutiveSummary(
                incident_title="Investigation",
                incident_status="partial_success",
                description="A partial investigation.",
                outcome="No cause established.",
                source_evidence_ids=["missing"],
            )
        )


def test_report_rejects_out_of_order_timeline():
    with pytest.raises(ValidationError, match="chronological"):
        _report(
            timeline=[
                ReportTimelineEvent(
                    event_id="later",
                    timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
                    description="Later event.",
                    source="logs",
                    event_type="observation",
                ),
                ReportTimelineEvent(
                    event_id="earlier",
                    timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    description="Earlier event.",
                    source="metrics",
                    event_type="observation",
                ),
            ]
        )


def test_report_rejects_timeline_with_unknown_evidence():
    with pytest.raises(ValidationError, match="Timeline references evidence"):
        _report(
            timeline=[
                ReportTimelineEvent(
                    event_id="event-1",
                    timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    description="Unknown source.",
                    source="logs",
                    evidence_ids=["missing"],
                    event_type="observation",
                )
            ]
        )


def test_report_rejects_unknown_finding_id():
    finding = RCAFinding(
        finding_id="finding-unknown",
        summary="A finding.",
        root_cause="An unrecognized cause.",
        supporting_evidence_ids=["log-1"],
        confidence=0.5,
        confidence_explanation="One signal.",
        causal_reasoning="The source supports this finding.",
    )
    with pytest.raises(ValidationError, match="unknown finding ID"):
        _report(
            root_cause_analysis=ReportRootCauseAnalysis(
                status="evidence_found",
                findings=[finding],
                primary_finding_id="finding-unknown",
                confidence=0.5,
            )
        )


def test_report_rejects_unknown_recommendation_id():
    recommendation = ActionRecommendation(
        recommendation_id="recommendation-unknown",
        title="Review the current evidence.",
        description="Compare the reported signal with the service observations.",
        category="diagnostic",
        priority="low",
        priority_rationale="Further review may clarify the report.",
        urgency="planned",
        rationale="The investigation remains incomplete.",
        supporting_evidence_ids=["log-1"],
        expected_impact="Clarify the current observation.",
        implementation_risk="low",
        implementation_effort="low",
        verification_steps=["Confirm whether the signal is present."],
        confidence=0.5,
        requires_human_approval=False,
    )
    with pytest.raises(ValidationError, match="not present in RecommendationResult"):
        _report(
            recommendation_sections=ReportRecommendationSections(
                diagnostic_actions=[recommendation]
            ),
            validation_context={
                "recommendation_ids": {"recommendation-from-result"}
            },
        )


def test_report_rejects_duplicate_evidence_references():
    evidence = _report().evidence_references[0]
    with pytest.raises(ValidationError, match="duplicate evidence IDs"):
        _report(evidence_references=[evidence, evidence])


def test_historical_evidence_cannot_be_classified_as_current_in_report():
    with pytest.raises(ValidationError, match="classified as historical"):
        EvidenceSourceGroup(
            source_type="historical_rag",
            source_classification="current",
        )


def test_report_preserves_legacy_constructor_contract():
    report = InvestigationReport(
        incident_id="INC-old",
        incident_summary="Existing callers remain compatible.",
        investigation_status="partial",
    )

    assert report.report_status == "partial"
    assert report.timeline == []
    assert report.evidence_references == []
