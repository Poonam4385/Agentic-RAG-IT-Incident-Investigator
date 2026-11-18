import asyncio

from app.agents.root_cause_agent import RootCauseAnalysisAgent
from app.graph.state import create_initial_state
from app.schemas import Evidence, IncidentRequest


def _evidence(evidence_id: str, service: str, source_name: str, description: str):
    return Evidence(
        evidence_id=evidence_id,
        source_type="application_logs" if source_name == "log" else "service_metrics",
        source_name=source_name,
        description=description,
        service=service,
        severity="error",
        observed_at="2026-10-01T10:00:00Z",
    )


def test_valid_evidence_produces_evidence_grounded_rca():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-100",
            description="Checkout API latency spike",
            affected_service="checkout",
            environment="production",
            severity="high",
        )
    )
    state["log_evidence"] = [_evidence("log-1", "checkout", "log", "Checkout requests are failing.")]
    state["metrics_evidence"] = [_evidence("metric-1", "checkout", "metrics", "CPU and latency increased.")]
    state["supervisor_decision"] = type(
        "Decision",
        (),
        {"status": "ready_for_rca"},
    )()

    result = asyncio.run(RootCauseAnalysisAgent().run(state))
    rca = result["rca_result"]
    assert rca.status == "evidence_found"
    assert rca.primary_finding is not None
    assert rca.primary_finding.supporting_evidence_ids


def test_no_evidence_returns_insufficient_result():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-200",
            description="No issue details",
            affected_service="checkout",
            environment="production",
            severity="medium",
        )
    )
    state["supervisor_decision"] = type(
        "Decision",
        (),
        {"status": "ready_for_rca"},
    )()

    result = asyncio.run(RootCauseAnalysisAgent().run(state))
    assert result["rca_result"].status == "insufficient_evidence"


def test_missing_supervisor_decision_is_rejected_safely():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-300",
            description="Checkout API latency spike",
            affected_service="checkout",
            environment="production",
            severity="high",
        )
    )
    state["log_evidence"] = [_evidence("log-2", "checkout", "log", "Checkout service errors detected.")]

    result = asyncio.run(RootCauseAnalysisAgent().run(state))
    assert result["rca_result"].status == "insufficient_evidence"
