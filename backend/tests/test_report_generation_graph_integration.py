import asyncio
from collections.abc import Mapping

from app.graph import run_investigation
from app.graph.workflow import build_investigation_graph
from app.schemas import Evidence, IncidentRequest, InvestigationReport
from app.schemas.recommendations import RecommendationResult


_BRANCH_OUTPUTS = {
    "historical_rag": ("historical_evidence", "historical_rag"),
    "log_analysis": ("log_evidence", "application_logs"),
    "metrics_analysis": ("metrics_evidence", "service_metrics"),
    "prometheus_analysis": ("prometheus_evidence", "prometheus"),
    "grafana_analysis": ("grafana_evidence", "grafana"),
}


class MockSpecialist:
    def __init__(self, name: str, *, return_evidence: bool):
        self.name = name
        self.return_evidence = return_evidence

    async def run(self, _state: Mapping):
        evidence_field, source_type = _BRANCH_OUTPUTS[self.name]
        evidence = (
            [
                Evidence(
                    evidence_id=f"{self.name}-evidence",
                    source_type=source_type,
                    source_name=self.name,
                    description=f"Observed signal from {self.name}.",
                    service="checkout",
                    observed_at="2026-03-01T10:00:00Z",
                )
            ]
            if self.return_evidence
            else []
        )
        return {
            evidence_field: evidence,
            "execution_metadata": {
                self.name: {
                    "status": "completed" if evidence else "no_evidence",
                    "evidence_count": len(evidence),
                }
            },
        }


class MockRecommendationAgent:
    async def run(self, state: Mapping):
        return {
            "recommendation_result": RecommendationResult(
                status="completed",
                incident_id=state.get("incident_id"),
                overall_summary="Mocked recommendation result.",
            )
        }


class MockReportAgent:
    def __init__(self):
        self.received_states = []

    async def run(self, state: Mapping):
        self.received_states.append(state)
        report = InvestigationReport(
            incident_id=state.get("incident_id"),
            incident_summary=state.get("incident_description", "Incident"),
            investigation_status="partial_success",
            report_status="partial",
        )
        return {
            "investigation_report": report,
            "final_report": report,
            "current_stage": "report_generated",
        }


class FailingReportAgent:
    async def run(self, _state: Mapping):
        raise RuntimeError("sensitive exception details")


def _config(*, has_evidence: bool):
    report_agent = MockReportAgent()
    return {
        "config": {
            "configurable": {
                "specialist_agents": {
                    name: MockSpecialist(name, return_evidence=has_evidence)
                    for name in _BRANCH_OUTPUTS
                },
                "recommendation_agent": MockRecommendationAgent(),
                "report_generation_agent": report_agent,
            }
        },
        "report_agent": report_agent,
    }


def _request():
    return IncidentRequest(
        incident_id="INC-report",
        description="Checkout service errors increased.",
        affected_service="checkout",
        environment="production",
    )


def test_report_node_is_connected_to_success_and_early_exit_paths():
    graph = build_investigation_graph(include_rca=True)
    graph_view = graph.get_graph()
    nodes = set(graph_view.nodes)
    edges = {(edge.source, edge.target) for edge in graph_view.edges}

    assert "report_generation" in nodes
    assert ("recommendation", "report_generation") in edges
    assert ("supervisor", "report_generation") in edges
    assert ("root_cause_analysis", "report_generation") in edges
    assert ("report_generation", "__end__") in edges


def test_non_ready_supervisor_still_generates_insufficient_report():
    config = _config(has_evidence=False)
    result = asyncio.run(
        run_investigation(_request(), config=config["config"], include_rca=True)
    )

    assert result["supervisor_decision"].status == "no_evidence"
    assert result["recommendation_result"] is None
    assert result["investigation_report"] is result["final_report"]
    assert len(config["report_agent"].received_states) == 1


def test_report_runs_after_recommendation_and_receives_its_result():
    config = _config(has_evidence=True)
    result = asyncio.run(
        run_investigation(_request(), config=config["config"], include_rca=True)
    )

    assert result["recommendation_result"].status == "completed"
    assert len(config["report_agent"].received_states) == 1
    assert (
        config["report_agent"].received_states[0]["recommendation_result"]
        is result["recommendation_result"]
    )


def test_invalid_rca_routes_to_report_without_running_recommendations(monkeypatch):
    async def invalid_rca_node(_state, _config=None):
        return {"rca_result": "invalid RCA"}

    monkeypatch.setattr(
        "app.graph.workflow.root_cause_analysis_node",
        invalid_rca_node,
    )
    config = _config(has_evidence=True)
    result = asyncio.run(
        run_investigation(_request(), config=config["config"], include_rca=True)
    )

    assert result["recommendation_result"] is None
    assert len(config["report_agent"].received_states) == 1


def test_report_node_failure_is_explicit_and_does_not_fabricate_findings():
    config = _config(has_evidence=False)["config"]
    config["configurable"]["report_generation_agent"] = FailingReportAgent()
    result = asyncio.run(
        run_investigation(_request(), config=config, include_rca=True)
    )

    report = result["investigation_report"]
    assert report.report_status == "failed"
    assert report.root_cause is None
    assert any("RuntimeError" in error for error in result["errors"])
    assert all("sensitive exception details" not in error for error in result["errors"])
