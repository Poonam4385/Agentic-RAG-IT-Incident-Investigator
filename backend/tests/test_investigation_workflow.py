import asyncio
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import ValidationError

from app.graph import run_investigation
from app.graph.workflow import (
    _SPECIALIST_NODES,
    build_investigation_graph,
    get_investigation_graph_diagram,
)
from app.schemas import Evidence, IncidentRequest


_EVIDENCE_FIELDS = {
    "historical_rag": ("historical_evidence", "historical_rag"),
    "log_analysis": ("log_evidence", "application_logs"),
    "metrics_analysis": ("metrics_evidence", "service_metrics"),
    "prometheus_analysis": ("prometheus_evidence", "prometheus"),
    "grafana_analysis": ("grafana_evidence", "grafana"),
}


def _evidence(agent_name: str, source_type: str) -> Evidence:
    return Evidence(
        evidence_id=f"evidence-{agent_name}",
        source_type=source_type,
        source_name=agent_name,
        description=f"Evidence from {agent_name}.",
    )


def _request(incident_id: str = "INC-100") -> IncidentRequest:
    return IncidentRequest(
        incident_id=incident_id,
        description="Checkout error rate increased.",
        affected_service="checkout",
        environment="production",
        severity="high",
        additional_context={"region": "west"},
    )


class MockSpecialist:
    def __init__(
        self,
        agent_name: str,
        *,
        evidence: bool = True,
        error: bool = False,
        warning: str | None = None,
        same_evidence_id: str | None = None,
        started: list[str] | None = None,
        completed: list[str] | None = None,
        all_started: asyncio.Event | None = None,
        expected_count: int = 0,
        mutate_state: bool = False,
    ) -> None:
        self.agent_name = agent_name
        self.include_evidence = evidence
        self.fail = error
        self.warning = warning
        self.same_evidence_id = same_evidence_id
        self.started = started
        self.completed = completed
        self.all_started = all_started
        self.expected_count = expected_count
        self.mutate_state = mutate_state
        self.received: list[dict[str, Any]] = []

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        self.received.append(
            {
                "incident_id": state["incident_id"],
                "incident_description": state["incident_description"],
                "affected_service": state["affected_service"],
                "environment": state["environment"],
                "start_time": state["start_time"],
                "end_time": state["end_time"],
            }
        )
        if self.started is not None:
            self.started.append(self.agent_name)
        if self.all_started is not None:
            if len(self.started or []) == self.expected_count:
                self.all_started.set()
            await self.all_started.wait()
        if self.mutate_state:
            state["additional_context"]["region"] = self.agent_name
        if self.fail:
            raise RuntimeError("mock branch failure")
        evidence_field, source_type = _EVIDENCE_FIELDS[self.agent_name]
        evidence_items = []
        if self.include_evidence:
            item = _evidence(self.agent_name, source_type)
            if self.same_evidence_id:
                item.evidence_id = self.same_evidence_id
            evidence_items = [item, item] if self.same_evidence_id else [item]
        update: dict[str, Any] = {
            evidence_field: evidence_items,
            "execution_metadata": {
                self.agent_name: {
                    "status": "completed" if evidence_items else "no_evidence",
                    "evidence_count": len(evidence_items),
                }
            },
        }
        if self.warning:
            update["warnings"] = [self.warning]
        if self.completed is not None:
            self.completed.append(self.agent_name)
        return update


def _agents(**overrides: MockSpecialist) -> dict[str, MockSpecialist]:
    return {
        agent_name: overrides.get(agent_name, MockSpecialist(agent_name))
        for agent_name, _ in _SPECIALIST_NODES
    }


def _config(agents: Mapping[str, MockSpecialist]) -> dict[str, Any]:
    return {"configurable": {"specialist_agents": dict(agents)}}


def test_graph_registers_six_nodes_and_fans_out_into_join():
    graph = build_investigation_graph()
    view = graph.get_graph()
    node_names = set(view.nodes)
    edges = {(edge.source, edge.target) for edge in view.edges}
    specialist_names = set(_EVIDENCE_FIELDS)

    assert specialist_names | {"evidence_aggregation", "__start__", "__end__"} == node_names
    assert {("__start__", name) for name in specialist_names} <= edges
    assert {(name, "evidence_aggregation") for name in specialist_names} <= edges
    assert ("evidence_aggregation", "__end__") in edges
    diagram = get_investigation_graph_diagram()
    assert "evidence_aggregation" in diagram
    assert all(name in diagram for name in specialist_names)


def test_five_branches_execute_concurrently_and_aggregation_waits_for_all():
    async def run():
        started: list[str] = []
        completed: list[str] = []
        all_started = asyncio.Event()
        agents = _agents(
            **{
                name: MockSpecialist(
                    name,
                    started=started,
                    completed=completed,
                    all_started=all_started,
                    expected_count=5,
                )
                for name in _EVIDENCE_FIELDS
            }
        )
        result = await asyncio.wait_for(
            run_investigation(_request(), config=_config(agents)),
            timeout=5,
        )
        return result, started, completed

    result, started, completed = asyncio.run(run())
    expected_nodes = set(_EVIDENCE_FIELDS)
    assert set(started) == expected_nodes
    assert set(completed) == expected_nodes
    assert {item.evidence_id for item in result["consolidated_evidence"]} == {
        f"evidence-{name}" for name in expected_nodes
    }
    assert set(result["execution_metadata"]) >= expected_nodes
    assert result["execution_metadata"]["evidence_aggregation"]["status"] == "completed"
    assert result["investigation_status"] == "success"


def test_all_branches_receive_the_same_initial_incident_data():
    agents = _agents()
    result = asyncio.run(run_investigation(_request(), config=_config(agents)))
    expected = {
        "incident_id": "INC-100",
        "incident_description": "Checkout error rate increased.",
        "affected_service": "checkout",
        "environment": "production",
        "start_time": None,
        "end_time": None,
    }

    for agent in agents.values():
        assert agent.received == [expected]
    assert result["incident_id"] == "INC-100"


def test_all_branch_evidence_is_preserved_and_historical_stays_distinct():
    result = asyncio.run(run_investigation(_request(), config=_config(_agents())))

    assert len(result["consolidated_evidence"]) == 5
    historical = next(
        item
        for item in result["consolidated_evidence"]
        if item.source_type == "historical_rag"
    )
    current = [
        item for item in result["consolidated_evidence"] if item is not historical
    ]
    assert historical.evidence_classification == "historical"
    assert all(item.evidence_classification == "current" for item in current)


def test_existing_reducer_deduplicates_repeated_evidence_ids():
    agents = _agents(
        log_analysis=MockSpecialist(
            "log_analysis", same_evidence_id="duplicate-log-evidence"
        )
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))
    log_items = [
        item
        for item in result["consolidated_evidence"]
        if item.evidence_id == "duplicate-log-evidence"
    ]

    assert len(log_items) == 1


def test_one_failed_branch_keeps_other_evidence_and_reports_partial_success():
    agents = _agents(
        prometheus_analysis=MockSpecialist("prometheus_analysis", error=True)
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))

    assert len(result["consolidated_evidence"]) == 4
    assert result["investigation_status"] == "partial_success"
    assert result["execution_metadata"]["prometheus_analysis"]["status"] == "failed"
    assert any("prometheus_analysis" in error for error in result["errors"])
    assert any(
        "prometheus" in gap.missing_sources
        for gap in result["evidence_gaps"]
    )


def test_multiple_failed_branches_keep_successful_evidence():
    agents = _agents(
        log_analysis=MockSpecialist("log_analysis", error=True),
        metrics_analysis=MockSpecialist("metrics_analysis", error=True),
        prometheus_analysis=MockSpecialist("prometheus_analysis", error=True),
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))

    assert len(result["consolidated_evidence"]) == 2
    assert result["investigation_status"] == "partial_success"
    assert len(result["errors"]) == 3


def test_all_failed_branches_produce_failed_result():
    agents = _agents(
        **{
            name: MockSpecialist(name, error=True)
            for name in _EVIDENCE_FIELDS
        }
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))

    assert result["consolidated_evidence"] == []
    assert result["investigation_status"] == "failed"
    assert len(result["errors"]) == 5
    assert all(
        result["execution_metadata"][name]["status"] == "failed"
        for name in _EVIDENCE_FIELDS
    )


def test_all_empty_branches_finish_as_no_evidence_without_root_cause():
    agents = _agents(
        **{
            name: MockSpecialist(name, evidence=False)
            for name in _EVIDENCE_FIELDS
        }
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))

    assert result["consolidated_evidence"] == []
    assert result["investigation_status"] == "no_evidence"
    assert result["selected_root_cause"] is None
    assert result["root_cause_findings"] == []
    assert result["warnings"]


def test_branch_warnings_errors_and_metadata_survive_aggregation():
    agents = _agents(
        log_analysis=MockSpecialist(
            "log_analysis",
            error=True,
        ),
        metrics_analysis=MockSpecialist(
            "metrics_analysis",
            warning="Metrics time filtering is unavailable.",
        ),
    )

    result = asyncio.run(run_investigation(_request(), config=_config(agents)))

    assert any("log_analysis" in error for error in result["errors"])
    assert "Metrics time filtering is unavailable." in result["warnings"]
    assert result["execution_metadata"]["metrics_analysis"]["status"] == "completed"
    assert result["execution_metadata"]["log_analysis"]["status"] == "failed"


def test_invalid_incident_request_is_rejected_before_graph_execution():
    agents = _agents()

    with pytest.raises(ValidationError):
        asyncio.run(
            run_investigation(
                {"incident_id": "bad", "description": "  "},
                config=_config(agents),
            )
        )
    assert all(not agent.received for agent in agents.values())


def test_repeated_invocations_have_independent_incident_state():
    agents_first = _agents()
    agents_second = _agents()
    first, second = asyncio.run(
        _run_two(
            _request("INC-FIRST"),
            _request("INC-SECOND"),
            agents_first,
            agents_second,
        )
    )

    assert first["incident_id"] == "INC-FIRST"
    assert second["incident_id"] == "INC-SECOND"
    assert all(
        agent.received[0]["incident_id"] == "INC-FIRST"
        for agent in agents_first.values()
    )
    assert all(
        agent.received[0]["incident_id"] == "INC-SECOND"
        for agent in agents_second.values()
    )


async def _run_two(request_one, request_two, agents_one, agents_two):
    first = await run_investigation(request_one, config=_config(agents_one))
    second = await run_investigation(request_two, config=_config(agents_two))
    return first, second


def test_workflow_does_not_mutate_request_or_nested_context():
    request = _request()
    agents = _agents(
        **{
            name: MockSpecialist(name, mutate_state=True)
            for name in _EVIDENCE_FIELDS
        }
    )

    asyncio.run(run_investigation(request, config=_config(agents)))

    assert request.additional_context == {"region": "west"}
