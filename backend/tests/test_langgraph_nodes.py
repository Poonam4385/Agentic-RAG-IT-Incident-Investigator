import asyncio

from app.graph import (
    SPECIALIST_NODE_FUNCTIONS,
    create_initial_state,
    evidence_aggregation_node,
    log_analysis_node,
)
from app.schemas import IncidentRequest


class FakeAgent:
    async def run(self, state):
        assert state["incident_description"] == "Test incident"
        return {"warnings": ["mock specialist completed"]}


def _state():
    return create_initial_state(IncidentRequest(description="Test incident"))


def test_exports_only_independent_specialist_and_aggregation_nodes():
    assert set(SPECIALIST_NODE_FUNCTIONS) == {
        "historical_rag",
        "log_analysis",
        "metrics_analysis",
        "prometheus_analysis",
        "grafana_analysis",
        "evidence_aggregation",
    }


def test_node_uses_injected_agent_and_returns_partial_update():
    state = _state()

    update = asyncio.run(
        log_analysis_node(
            state,
            {"configurable": {"specialist_agents": {"log_analysis": FakeAgent()}}},
        )
    )

    assert update == {"warnings": ["mock specialist completed"]}
    assert state["warnings"] == []


def test_mcp_node_without_shared_adapter_returns_explicit_failure():
    update = asyncio.run(log_analysis_node(_state()))

    assert update["errors"]
    assert update["evidence_gaps"]
    assert update["execution_metadata"]["log_analysis"]["status"] == "failed"


def test_aggregation_node_is_a_pure_partial_state_update():
    state = _state()

    update = evidence_aggregation_node(state)

    assert update["consolidated_evidence"] == []
    assert update["current_stage"] == "evidence_aggregated"
    assert state["current_stage"] == "initialized"
