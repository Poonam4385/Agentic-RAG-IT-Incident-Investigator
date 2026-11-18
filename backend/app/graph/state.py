"""Typed shared state and idempotent reducers for future LangGraph branches.

Evidence and finding lists use ID-keyed merge reducers: parallel branch updates
are combined without overwriting one another, repeated IDs replace their prior
entry in place (so retries do not duplicate evidence), and an empty update is a
neutral update. Operational evidence remains split by source, while shared
observation, gap, error, and warning lists are merged independently.
Execution metadata is keyed by specialist name: parallel specialists add
independent entries, while retrying one specialist replaces only its own entry.
"""

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, TypedDict

from app.schemas import (
    AgentObservation,
    Evidence,
    EvidenceGap,
    IncidentRequest,
    InvestigationReport,
    InvestigationStatus,
    RCAResult,
    Recommendation,
    RecommendationResult,
    RootCauseFinding,
    SupervisorDecision,
)


def _record_data(record: Any) -> Any:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    return record


def _record_id(record: Any, id_fields: tuple[str, ...]) -> str | None:
    for field in id_fields:
        if isinstance(record, Mapping):
            value = record.get(field)
        else:
            value = getattr(record, field, None)
        if isinstance(value, str) and value:
            return f"{field}:{value}"
    return None


def _merge_records(
    current: list[Any],
    update: list[Any],
    id_fields: tuple[str, ...],
) -> list[Any]:
    merged = list(current)
    positions: dict[str, int] = {}
    for index, record in enumerate(merged):
        record_id = _record_id(record, id_fields)
        if record_id is not None:
            positions[record_id] = index

    for record in update:
        record_id = _record_id(record, id_fields)
        if record_id is None:
            record_id = "content:" + json.dumps(
                _record_data(record), sort_keys=True, default=str
            )
        existing_index = positions.get(record_id)
        if existing_index is None:
            positions[record_id] = len(merged)
            merged.append(record)
        else:
            merged[existing_index] = record
    return merged


def merge_by_id(current: list[Any], update: list[Any]) -> list[Any]:
    """Merge schema-backed records by their stable entity IDs."""
    return _merge_records(
        current,
        update,
        (
            "evidence_id",
            "observation_id",
            "gap_id",
            "finding_id",
            "recommendation_id",
        ),
    )


def merge_external_records(
    current: list[dict[str, Any]], update: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge variable RAG match records by chunk/incident ID or stable content."""
    return _merge_records(current, update, ("chunk_id", "incident_id"))


def merge_unique_strings(current: list[str], update: list[str]) -> list[str]:
    """Append unique error/warning strings while preserving arrival order."""
    return list(dict.fromkeys([*current, *update]))


def merge_execution_metadata(
    current: dict[str, dict[str, Any]],
    update: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge parallel agent metadata by agent key; retries replace that agent's entry."""
    return {**current, **update}


class InvestigationState(TypedDict):
    """State shape shared by all future investigation graph nodes."""

    incident_id: str | None
    incident_description: str
    affected_service: str | None
    environment: str | None
    severity: str | None
    start_time: datetime | None
    end_time: datetime | None
    additional_context: dict[str, Any] | None

    investigation_status: InvestigationStatus
    current_stage: str
    execution_metadata: Annotated[
        dict[str, dict[str, Any]], merge_execution_metadata
    ]

    historical_evidence: Annotated[list[Evidence], merge_by_id]
    historical_incident_matches: Annotated[
        list[dict[str, Any]], merge_external_records
    ]
    rag_observations: Annotated[list[AgentObservation], merge_by_id]

    log_evidence: Annotated[list[Evidence], merge_by_id]
    metrics_evidence: Annotated[list[Evidence], merge_by_id]
    prometheus_evidence: Annotated[list[Evidence], merge_by_id]
    grafana_evidence: Annotated[list[Evidence], merge_by_id]
    consolidated_evidence: Annotated[list[Evidence], merge_by_id]

    observations: Annotated[list[AgentObservation], merge_by_id]
    evidence_gaps: Annotated[list[EvidenceGap], merge_by_id]
    root_cause_findings: Annotated[list[RootCauseFinding], merge_by_id]
    selected_root_cause: RootCauseFinding | None
    recommendations: Annotated[list[Recommendation], merge_by_id]

    supervisor_decision: SupervisorDecision | None
    rca_result: RCAResult | None
    recommendation_result: RecommendationResult | None
    investigation_report: InvestigationReport | None
    final_report: InvestigationReport | None
    errors: Annotated[list[str], merge_unique_strings]
    warnings: Annotated[list[str], merge_unique_strings]


def create_initial_state(request: IncidentRequest) -> InvestigationState:
    """Create a fully initialized state from a validated incident request."""
    return InvestigationState(
        incident_id=request.incident_id,
        incident_description=request.description,
        affected_service=request.affected_service,
        environment=request.environment,
        severity=request.severity,
        start_time=request.start_time,
        end_time=request.end_time,
        additional_context=request.additional_context,
        investigation_status="pending",
        current_stage="initialized",
        execution_metadata={},
        historical_evidence=[],
        historical_incident_matches=[],
        rag_observations=[],
        log_evidence=[],
        metrics_evidence=[],
        prometheus_evidence=[],
        grafana_evidence=[],
        consolidated_evidence=[],
        observations=[],
        evidence_gaps=[],
        root_cause_findings=[],
        selected_root_cause=None,
        recommendations=[],
        supervisor_decision=None,
        rca_result=None,
        recommendation_result=None,
        investigation_report=None,
        final_report=None,
        errors=[],
        warnings=[],
    )
