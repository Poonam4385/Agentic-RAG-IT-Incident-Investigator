from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas import (
    AgentObservation,
    Evidence,
    EvidenceGap,
    IncidentRequest,
    InvestigationReport,
    Recommendation,
    RootCauseFinding,
)


def test_valid_incident_request():
    request = IncidentRequest(
        incident_id="INC-1",
        description="  API latency increased  ",
        affected_service="some-service",
        environment="production",
        severity="high",
        additional_context={"region": "west"},
    )

    assert request.description == "API latency increased"
    assert request.affected_service == "some-service"
    assert request.additional_context == {"region": "west"}


@pytest.mark.parametrize("description", ["", "  ", "\t"])
def test_empty_incident_description_is_rejected(description):
    with pytest.raises(ValidationError, match="description"):
        IncidentRequest(description=description)


def test_invalid_incident_time_range_is_rejected():
    with pytest.raises(ValidationError, match="end_time"):
        IncidentRequest(
            description="Issue",
            start_time=datetime(2026, 1, 2, tzinfo=timezone.utc),
            end_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_incompatible_incident_timezones_are_rejected_cleanly():
    with pytest.raises(ValidationError, match="compatible timezone information"):
        IncidentRequest(
            description="Issue",
            start_time=datetime(2026, 1, 1),
            end_time=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )


def test_valid_evidence_creation():
    evidence = Evidence(
        evidence_id="ev-1",
        source_type="prometheus",
        source_name="prometheus-query",
        description="Observed elevated request errors.",
        service="api",
        raw_reference={"query": "up"},
    )

    assert evidence.evidence_classification == "current"
    assert evidence.source_type == "prometheus"


def test_historical_evidence_is_classified_separately():
    evidence = Evidence(
        evidence_id="ev-historical",
        source_type="historical_rag",
        source_name="incident-corpus",
        description="Prior database degradation incident.",
    )

    assert evidence.evidence_classification == "historical"
    with pytest.raises(ValidationError, match="must be classified as historical"):
        Evidence(
            evidence_id="ev-wrong",
            source_type="historical_rag",
            source_name="incident-corpus",
            description="Historical record.",
            evidence_classification="current",
        )


@pytest.mark.parametrize("source_type", [
    "application_logs", "service_metrics", "prometheus", "grafana"
])
def test_current_operational_evidence_is_classified(source_type):
    evidence = Evidence(
        evidence_id=f"ev-{source_type}",
        source_type=source_type,
        source_name=source_type,
        description="Current observation.",
    )

    assert evidence.evidence_classification == "current"


@pytest.mark.parametrize("confidence", [0, 1, 0.5])
def test_root_cause_confidence_boundaries_are_valid(confidence):
    finding = RootCauseFinding(
        finding_id="cause-1",
        probable_cause="Possible database saturation.",
        confidence=confidence,
        explanation="Evidence aligns with database pressure.",
    )

    assert finding.confidence == confidence


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_root_cause_confidence_out_of_range_is_rejected(confidence):
    with pytest.raises(ValidationError, match="confidence"):
        RootCauseFinding(
            finding_id="cause-1",
            probable_cause="Possible cause.",
            confidence=confidence,
            explanation="Evidence is limited.",
        )


def test_recommendation_is_advisory_only():
    recommendation = Recommendation(
        recommendation_id="rec-1",
        action="Review database saturation metrics.",
        rationale="Current evidence suggests resource pressure.",
        priority="high",
        expected_outcome="Confirm or rule out database saturation.",
        supporting_evidence_ids=["ev-1"],
    )

    assert recommendation.advisory_only is True
    with pytest.raises(ValidationError):
        Recommendation(
            recommendation_id="rec-2",
            action="Change infrastructure.",
            rationale="Not applicable.",
            priority="high",
            expected_outcome="Unknown.",
            advisory_only=False,
        )


def test_investigation_report_creation():
    observation = AgentObservation(
        observation_id="obs-1",
        agent_name="historical-analysis",
        description="A prior incident showed similar symptoms.",
        evidence_ids=["ev-historical"],
        evidence_classification="historical",
    )
    cause = RootCauseFinding(
        finding_id="cause-1",
        probable_cause="Potential database degradation.",
        confidence=0.7,
        supporting_evidence_ids=["ev-current"],
        explanation="Current errors align with historical evidence.",
    )
    report = InvestigationReport(
        incident_id="INC-1",
        incident_summary="API latency and error rate increased.",
        affected_service="api",
        investigation_status="partial",
        observations=[observation],
        historical_findings=[cause],
        root_cause=cause,
        evidence_gaps=[
            EvidenceGap(gap_id="gap-1", description="No direct DB telemetry.")
        ],
        limitations=["Historical evidence is not proof of current cause."],
    )

    assert report.historical_findings[0].finding_id == "cause-1"
    assert report.current_findings == []
    assert report.generated_at.tzinfo is not None
