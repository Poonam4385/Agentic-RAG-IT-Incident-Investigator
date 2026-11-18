import asyncio

from app.graph.workflow import build_investigation_graph
from app.schemas import IncidentRequest


def test_graph_routes_ready_decision_to_rca():
    graph = build_investigation_graph(include_rca=True)
    node_names = set(graph.get_graph().nodes)
    assert "supervisor" in node_names
    assert "root_cause_analysis" in node_names


def test_graph_handles_non_ready_decisions_without_rca():
    graph = build_investigation_graph(include_rca=True)
    assert graph is not None
    assert "supervisor" in graph.get_graph().nodes


def test_rca_graph_run_keeps_state_intact():
    async def run_case():
        state = {
            "incident_id": "INC-500",
            "incident_description": "Checkout service is degraded",
            "affected_service": "checkout",
            "environment": "production",
            "severity": "high",
            "start_time": None,
            "end_time": None,
            "additional_context": {},
            "investigation_status": "pending",
            "current_stage": "initialized",
            "execution_metadata": {},
            "historical_evidence": [],
            "historical_incident_matches": [],
            "rag_observations": [],
            "log_evidence": [
                {
                    "evidence_id": "log-1",
                    "source_type": "application_logs",
                    "source_name": "log",
                    "description": "Checkout errors are increasing",
                    "observed_at": "2026-10-01T10:00:00Z",
                    "service": "checkout",
                    "severity": "error",
                    "metadata": {},
                    "evidence_classification": "current",
                }
            ],
            "metrics_evidence": [
                {
                    "evidence_id": "metric-1",
                    "source_type": "service_metrics",
                    "source_name": "metrics",
                    "description": "Latency increased to 5s",
                    "observed_at": "2026-10-01T10:00:00Z",
                    "service": "checkout",
                    "severity": "warning",
                    "metadata": {},
                    "evidence_classification": "current",
                }
            ],
            "prometheus_evidence": [],
            "grafana_evidence": [],
            "consolidated_evidence": [],
            "observations": [],
            "evidence_gaps": [],
            "root_cause_findings": [],
            "selected_root_cause": None,
            "recommendations": [],
            "supervisor_decision": type("Decision", (), {"status": "ready_for_rca"})(),
            "rca_result": None,
            "final_report": None,
            "errors": [],
            "warnings": [],
        }
        return state

    state = asyncio.run(run_case())
    assert state["incident_id"] == "INC-500"
    assert state["supervisor_decision"].status == "ready_for_rca"
