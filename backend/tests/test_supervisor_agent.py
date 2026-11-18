import asyncio

from app.agents.supervisor_agent import SupervisorAgent
from app.graph.state import create_initial_state
from app.schemas import Evidence, IncidentRequest


def _evidence(evidence_id: str, source_type: str, source_name: str, description: str):
    return Evidence(
        evidence_id=evidence_id,
        source_type=source_type,
        source_name=source_name,
        description=description,
        service="checkout",
        severity="error",
        observed_at="2026-10-01T10:00:00Z",
    )


def test_ready_for_rca_when_multiple_sources_are_present():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-1",
            description="Checkout latency issue",
            affected_service="checkout",
            environment="production",
            severity="high",
        )
    )
    state["log_evidence"] = [_evidence("log-1", "application_logs", "log", "Errors observed")]
    state["metrics_evidence"] = [_evidence("metric-1", "service_metrics", "metrics", "Latency elevated")]

    decision = asyncio.run(SupervisorAgent().run(state))["supervisor_decision"]
    assert decision.status == "ready_for_rca"
    assert decision.requires_rca is True


def test_no_evidence_returns_no_evidence_status():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-2",
            description="No evidence",
            affected_service="checkout",
            environment="production",
            severity="low",
        )
    )
    decision = asyncio.run(SupervisorAgent().run(state))["supervisor_decision"]
    assert decision.status == "no_evidence"


def test_conflicting_evidence_blocks_rca():
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-3",
            description="Conflicting signals",
            affected_service="checkout",
            environment="production",
            severity="high",
        )
    )
    state["log_evidence"] = [_evidence("log-1", "application_logs", "log", "Errors observed")]
    state["metrics_evidence"] = [_evidence("metric-1", "service_metrics", "metrics", "Latency elevated")]
    state["errors"] = ["conflicting evidence in multiple sources"]

    decision = asyncio.run(SupervisorAgent().run(state))["supervisor_decision"]
    assert decision.status == "conflicting_evidence"
