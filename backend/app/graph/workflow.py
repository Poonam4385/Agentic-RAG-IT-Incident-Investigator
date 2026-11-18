"""Executable parallel LangGraph workflow for incident investigations."""

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents._specialist_utils import execution_metadata, gap
from app.graph.nodes import (
    evidence_aggregation_node,
    grafana_analysis_node,
    historical_rag_node,
    log_analysis_node,
    metrics_analysis_node,
    prometheus_analysis_node,
    recommendation_node,
    report_generation_node,
    root_cause_analysis_node,
    supervisor_node,
)
from app.graph.state import InvestigationState, create_initial_state
from app.schemas import IncidentRequest
from app.schemas.evidence import Evidence
from app.schemas.rca import RCAResult


_SPECIALIST_NODES = (
    ("historical_rag", historical_rag_node),
    ("log_analysis", log_analysis_node),
    ("metrics_analysis", metrics_analysis_node),
    ("prometheus_analysis", prometheus_analysis_node),
    ("grafana_analysis", grafana_analysis_node),
)
_AGGREGATION_NODE = "evidence_aggregation"
_SOURCE_BY_NODE = {
    "historical_rag": "historical_rag",
    "log_analysis": "application_logs",
    "metrics_analysis": "service_metrics",
    "prometheus_analysis": "prometheus",
    "grafana_analysis": "grafana",
}
_NodeFunction = Callable[
    [InvestigationState, RunnableConfig | None],
    Awaitable[dict[str, Any]],
]


def _isolate_specialist_failure(
    node_name: str, node_function: _NodeFunction
) -> _NodeFunction:
    """Keep unexpected single-node failures in state instead of aborting fan-out."""
    async def run(
        state: InvestigationState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        try:
            return await node_function(state, config)
        except Exception as exc:
            message = (
                f"Specialist node '{node_name}' failed unexpectedly "
                f"({exc.__class__.__name__})."
            )
            source_type = _SOURCE_BY_NODE[node_name]
            return {
                "errors": [message],
                "evidence_gaps": [
                    gap(
                        node_name,
                        "node-failed",
                        f"Specialist node '{node_name}' failed before returning results.",
                        source_type,
                    )
                ],
                "execution_metadata": {
                    node_name: execution_metadata(
                        status="failed",
                        started_at=started_at,
                        evidence_count=0,
                        error=message,
                    )
                },
            }

    return run


def _route_after_supervisor(state: InvestigationState) -> str:
    """Route the graph based on the supervisor decision after evidence aggregation."""
    decision = state.get("supervisor_decision")
    status = getattr(decision, "status", None)
    if status is None and isinstance(decision, Mapping):
        status = decision.get("status")
    if status == "ready_for_rca":
        return "root_cause_analysis"
    return "report_generation"


def _route_after_rca(state: InvestigationState) -> str:
    """Only continue when RCA has a supported primary finding."""
    result = state.get("rca_result")
    try:
        validated_result = RCAResult.model_validate(result)
        evidence_by_id = {
            evidence.evidence_id: evidence
            for field in (
                "consolidated_evidence",
                "historical_evidence",
                "log_evidence",
                "metrics_evidence",
                "prometheus_evidence",
                "grafana_evidence",
            )
            for item in state.get(field, []) or []
            for evidence in [Evidence.model_validate(item)]
        }
    except (TypeError, ValueError):
        return "report_generation"
    finding = validated_result.primary_finding
    if (
        validated_result.status not in {"evidence_found", "partial"}
        or finding is None
        or not finding.supporting_evidence_ids
    ):
        return "report_generation"
    references = set(finding.supporting_evidence_ids)
    references.update(finding.contradicting_evidence_ids)
    references.update(
        evidence_id
        for event in validated_result.timeline
        for evidence_id in event.evidence_ids
    )
    for hypothesis in [
        *validated_result.hypotheses,
        *validated_result.alternative_hypotheses,
    ]:
        references.update(hypothesis.supporting_evidence_ids)
        references.update(hypothesis.contradicting_evidence_ids)
    if not references <= evidence_by_id.keys():
        return "report_generation"
    if not any(
        evidence_by_id[evidence_id].evidence_classification == "current"
        for evidence_id in finding.supporting_evidence_ids
    ):
        return "report_generation"
    return "recommendation"


def build_investigation_graph(
    *,
    include_rca: bool = False,
) -> CompiledStateGraph:
    """Build and compile the investigation graph.

    By default, the classic fan-out/join workflow is used for backwards compatibility.
    When include_rca=True, the graph includes the supervisor, RCA, and
    conditional recommendation and report-generation nodes.
    """
    builder = StateGraph(InvestigationState)
    for node_name, node_function in _SPECIALIST_NODES:
        builder.add_node(
            node_name, _isolate_specialist_failure(node_name, node_function)
        )
        builder.add_edge(START, node_name)

    builder.add_node(_AGGREGATION_NODE, evidence_aggregation_node)
    builder.add_edge(
        [node_name for node_name, _ in _SPECIALIST_NODES],
        _AGGREGATION_NODE,
    )

    if include_rca:
        builder.add_node("supervisor", supervisor_node)
        builder.add_edge(_AGGREGATION_NODE, "supervisor")
        builder.add_node("report_generation", report_generation_node)
        builder.add_node("root_cause_analysis", root_cause_analysis_node)
        builder.add_conditional_edges(
            "supervisor",
            _route_after_supervisor,
            {
                "root_cause_analysis": "root_cause_analysis",
                "report_generation": "report_generation",
            },
        )
        builder.add_node("recommendation", recommendation_node)
        builder.add_conditional_edges(
            "root_cause_analysis",
            _route_after_rca,
            {
                "recommendation": "recommendation",
                "report_generation": "report_generation",
            },
        )
        builder.add_edge("recommendation", "report_generation")
        builder.add_edge("report_generation", END)
        return builder.compile()

    builder.add_edge(_AGGREGATION_NODE, END)
    return builder.compile()


_INVESTIGATION_GRAPH = build_investigation_graph()


async def run_investigation(
    request: IncidentRequest | Mapping[str, Any],
    *,
    config: RunnableConfig | None = None,
    include_rca: bool = False,
) -> InvestigationState:
    """Validate a request, initialize independent state, and run all branches."""
    validated_request = IncidentRequest.model_validate(request)
    initial_state = create_initial_state(validated_request.model_copy(deep=True))
    graph = build_investigation_graph(include_rca=include_rca)
    result = await graph.ainvoke(initial_state, config=config)
    return InvestigationState(**result)


def get_investigation_graph_diagram() -> str:
    """Return a Mermaid diagram of the compiled fan-out and aggregation graph."""
    return _INVESTIGATION_GRAPH.get_graph().draw_mermaid()
