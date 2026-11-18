import asyncio
from collections.abc import Mapping

import pytest

from app.graph import run_investigation
from app.graph.workflow import build_investigation_graph
from app.schemas import Evidence, IncidentRequest, InvestigationReport
from app.schemas.recommendations import RecommendationResult
from app.schemas.rca import RCAFinding, RCAResult


_BRANCH_OUTPUTS = {
    "historical_rag": ("historical_evidence", "historical_rag"),
    "log_analysis": ("log_evidence", "application_logs"),
    "metrics_analysis": ("metrics_evidence", "service_metrics"),
    "prometheus_analysis": ("prometheus_evidence", "prometheus"),
    "grafana_analysis": ("grafana_evidence", "grafana"),
}


class MockSpecialist:
    def __init__(self, name: str, *, return_evidence: bool = True):
        self.name = name
        self.return_evidence = return_evidence

    async def run(self, _state: Mapping):
        evidence_field, source_type = _BRANCH_OUTPUTS[self.name]
        evidence = []
        if self.return_evidence:
            evidence = [
                Evidence(
                    evidence_id=f"{self.name}-evidence",
                    source_type=source_type,
                    source_name=self.name,
                    description=f"Observed signal from {self.name}.",
                    service="checkout",
                    severity="error" if source_type == "application_logs" else None,
                    observed_at="2026-10-01T10:00:00Z",
                )
            ]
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
    def __init__(self, *, failure: bool = False):
        self.failure = failure
        self.received_rca = []

    async def run(self, state: Mapping):
        self.received_rca.append(state.get("rca_result"))
        if self.failure:
            raise RuntimeError("model details must not escape")
        return {
            "recommendation_result": RecommendationResult(
                status="completed",
                incident_id=state.get("incident_id"),
                overall_summary="Mocked advisory recommendation result.",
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


def _request(incident_id: str = "INC-800"):
    return IncidentRequest(
        incident_id=incident_id,
        description="Checkout error rate increased.",
        affected_service="checkout",
        environment="production",
        severity="high",
    )


def _config(recommendation_agent: MockRecommendationAgent, *, evidence: bool = True):
    specialists = {
        name: MockSpecialist(name, return_evidence=evidence)
        for name in _BRANCH_OUTPUTS
    }
    return {
        "configurable": {
            "specialist_agents": specialists,
            "recommendation_agent": recommendation_agent,
            "report_generation_agent": MockReportAgent(),
        }
    }


def test_rca_enabled_graph_registers_recommendation_after_rca():
    graph = build_investigation_graph(include_rca=True)
    graph_view = graph.get_graph()
    nodes = set(graph_view.nodes)
    edges = {(edge.source, edge.target) for edge in graph_view.edges}

    assert {"root_cause_analysis", "recommendation"} <= nodes
    assert ("root_cause_analysis", "recommendation") in edges
    assert {"report_generation"} <= nodes
    assert ("recommendation", "report_generation") in edges
    assert ("report_generation", "__end__") in edges


def test_valid_rca_runs_recommendation_after_rca_and_preserves_evidence():
    agent = MockRecommendationAgent()
    result = asyncio.run(
        run_investigation(
            _request(),
            config=_config(agent),
            include_rca=True,
        )
    )

    assert len(agent.received_rca) == 1
    assert agent.received_rca[0].status == "evidence_found"
    assert result["recommendation_result"].status == "completed"
    assert result["investigation_report"] is result["final_report"]
    assert result["rca_result"] is agent.received_rca[0]
    evidence_ids = {item.evidence_id for item in result["consolidated_evidence"]}
    assert "log_analysis-evidence" in evidence_ids
    assert len(evidence_ids) == 5


def test_no_evidence_prevents_rca_recommendation_and_stays_safe():
    agent = MockRecommendationAgent()
    config = _config(agent, evidence=False)
    result = asyncio.run(
        run_investigation(
            _request(),
            config=config,
            include_rca=True,
        )
    )
    assert agent.received_rca == []
    assert result["supervisor_decision"].status == "no_evidence"
    assert result["recommendation_result"] is None


def test_insufficient_rca_does_not_run_recommendation(monkeypatch):
    async def insufficient_rca_node(state, _config=None):
        return {
            "rca_result": RCAResult(
                status="insufficient_evidence",
                incident_summary=state["incident_description"],
                overall_confidence=0.0,
                confidence_explanation="Not enough evidence.",
                analysis_summary="No cause was established.",
            )
        }

    monkeypatch.setattr(
        "app.graph.workflow.root_cause_analysis_node",
        insufficient_rca_node,
    )
    agent = MockRecommendationAgent()
    result = asyncio.run(
        run_investigation(
            _request(),
            config=_config(agent),
            include_rca=True,
        )
    )

    assert agent.received_rca == []
    assert result["rca_result"].status == "insufficient_evidence"
    assert result["recommendation_result"] is None


@pytest.mark.parametrize("status", ["failed", "partial"])
def test_failed_or_unsupported_rca_does_not_run_recommendation(monkeypatch, status):
    async def rca_node(state, _config=None):
        return {
            "rca_result": RCAResult(
                status=status,
                incident_summary=state["incident_description"],
                primary_finding=RCAFinding(
                    finding_id="invalid-finding",
                    summary="No supported conclusion.",
                    root_cause="Unknown.",
                    supporting_evidence_ids=["unknown-evidence"],
                    confidence=0.1,
                    confidence_explanation="Unsupported.",
                    causal_reasoning="No basis.",
                ),
                overall_confidence=0.1,
                confidence_explanation="Unsupported.",
                analysis_summary="No safe recommendation basis.",
            )
        }

    monkeypatch.setattr("app.graph.workflow.root_cause_analysis_node", rca_node)
    agent = MockRecommendationAgent()
    result = asyncio.run(
        run_investigation(
            _request(),
            config=_config(agent),
            include_rca=True,
        )
    )
    assert agent.received_rca == []
    assert result["recommendation_result"] is None


def test_invalid_rca_evidence_references_do_not_route_to_recommendation(monkeypatch):
    async def rca_node(state, _config=None):
        return {
            "rca_result": RCAResult(
                status="evidence_found",
                incident_summary=state["incident_description"],
                primary_finding=RCAFinding(
                    finding_id="finding-1",
                    summary="Errors observed.",
                    root_cause="Checkout is degraded.",
                    supporting_evidence_ids=["unknown-evidence"],
                    confidence=0.6,
                    confidence_explanation="Limited.",
                    causal_reasoning="Unknown evidence.",
                ),
                overall_confidence=0.6,
                confidence_explanation="Limited.",
                analysis_summary="Invalid source reference.",
            )
        }

    monkeypatch.setattr("app.graph.workflow.root_cause_analysis_node", rca_node)
    agent = MockRecommendationAgent()
    result = asyncio.run(
        run_investigation(
            _request(),
            config=_config(agent),
            include_rca=True,
        )
    )
    assert agent.received_rca == []
    assert result["rca_result"].primary_finding.supporting_evidence_ids == [
        "unknown-evidence"
    ]
    assert result["recommendation_result"] is None


def test_recommendation_failure_preserves_rca_and_other_state():
    agent = MockRecommendationAgent(failure=True)
    result = asyncio.run(
        run_investigation(
            _request(),
            config=_config(agent),
            include_rca=True,
        )
    )

    assert result["recommendation_result"].status == "failed"
    assert result["rca_result"].status == "evidence_found"
    assert len(result["consolidated_evidence"]) == 5
    assert "model details must not escape" not in " ".join(result["errors"])


def test_repeated_investigations_do_not_reuse_recommendation_state():
    agent = MockRecommendationAgent()
    config = _config(agent)

    first = asyncio.run(
        run_investigation(_request("INC-801"), config=config, include_rca=True)
    )
    second = asyncio.run(
        run_investigation(_request("INC-802"), config=config, include_rca=True)
    )

    assert first["recommendation_result"].incident_id == "INC-801"
    assert second["recommendation_result"].incident_id == "INC-802"
    assert first["recommendation_result"] is not second["recommendation_result"]
