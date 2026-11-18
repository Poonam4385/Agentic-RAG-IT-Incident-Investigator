from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.rca import RCAFinding, RCAResult, RCATimelineEvent


def test_valid_rca_result():
    result = RCAResult(
        status="evidence_found",
        incident_summary="Checkout latency spike",
        primary_finding=RCAFinding(
            finding_id="finding-1",
            summary="Service degradation detected",
            root_cause="Checkout service is degraded.",
            affected_services=["checkout"],
            contributing_factors=["database saturation"],
            supporting_evidence_ids=["e1"],
            contradicting_evidence_ids=[],
            confidence=0.85,
            confidence_explanation="Multiple sources align.",
            causal_reasoning="The service saw a sustained issue.",
        ),
        timeline=[
            RCATimelineEvent(
                event_id="t1",
                timestamp=datetime.now(timezone.utc),
                service="checkout",
                source="log",
                description="Error spike",
                evidence_ids=["e1"],
                event_type="error",
            )
        ],
        verified_facts=["Service saw high error rate."],
        hypotheses=[],
        evidence_gaps=[],
        unresolved_conflicts=[],
        overall_confidence=0.85,
        confidence_explanation="Multiple sources align.",
        analysis_summary="Observations align.",
    )
    assert result.status == "evidence_found"


def test_invalid_confidence_is_rejected():
    with pytest.raises(ValidationError):
        RCAFinding(
            finding_id="f",
            summary="bad",
            root_cause="too high",
            supporting_evidence_ids=["e1"],
            contradicting_evidence_ids=[],
            confidence=1.5,
            confidence_explanation="bad",
            causal_reasoning="bad",
        )


def test_insufficient_evidence_result_is_valid_without_primary_finding():
    result = RCAResult(
        status="insufficient_evidence",
        incident_summary="No data",
        primary_finding=None,
        alternative_hypotheses=[],
        timeline=[],
        verified_facts=[],
        hypotheses=[],
        evidence_gaps=["Missing evidence"],
        unresolved_conflicts=[],
        overall_confidence=0.0,
        confidence_explanation="Not enough evidence.",
        analysis_summary="Not enough data for RCA.",
    )
    assert result.status == "insufficient_evidence"
    assert result.primary_finding is None


def test_missing_primary_finding_rejected_for_supported_result():
    with pytest.raises(ValidationError):
        RCAResult(
            status="evidence_found",
            incident_summary="incident",
            primary_finding=None,
            alternative_hypotheses=[],
            timeline=[],
            verified_facts=[],
            hypotheses=[],
            evidence_gaps=[],
            unresolved_conflicts=[],
            overall_confidence=0.8,
            confidence_explanation="analysis",
            analysis_summary="analysis",
        )
