from app.graph import InvestigationState, create_initial_state
from app.graph.state import (
    merge_by_id,
    merge_external_records,
    merge_unique_strings,
)
from app.schemas import (
    AgentObservation,
    Evidence,
    EvidenceGap,
    IncidentRequest,
    Recommendation,
    RootCauseFinding,
)


def evidence(evidence_id, source_type):
    return Evidence(
        evidence_id=evidence_id,
        source_type=source_type,
        source_name=source_type,
        description=f"{source_type} observation",
    )


def test_state_initialization():
    state: InvestigationState = create_initial_state(
        IncidentRequest(
            incident_id="INC-2",
            description="Database errors observed.",
            affected_service="api",
        )
    )

    assert state["incident_id"] == "INC-2"
    assert state["incident_description"] == "Database errors observed."
    assert state["investigation_status"] == "pending"
    assert state["historical_evidence"] == []
    assert state["log_evidence"] == []
    assert state["investigation_report"] is None
    assert state["final_report"] is None


def test_state_updates_historical_rag_evidence_and_matches():
    first = evidence("hist-1", "historical_rag")
    state = create_initial_state(IncidentRequest(description="Current incident"))

    state["historical_evidence"] = merge_by_id(
        state["historical_evidence"], [first]
    )
    state["historical_incident_matches"] = merge_external_records(
        state["historical_incident_matches"],
        [{"chunk_id": "chunk-1", "incident_id": "INC-H1"}],
    )

    assert state["historical_evidence"][0].evidence_classification == "historical"
    assert state["historical_incident_matches"][0]["chunk_id"] == "chunk-1"


def test_each_operational_source_has_independent_evidence_field():
    state = create_initial_state(IncidentRequest(description="Current incident"))
    updates = {
        "log_evidence": evidence("log-1", "application_logs"),
        "metrics_evidence": evidence("metric-1", "service_metrics"),
        "prometheus_evidence": evidence("prom-1", "prometheus"),
        "grafana_evidence": evidence("graf-1", "grafana"),
    }

    for field, item in updates.items():
        state[field] = merge_by_id(state[field], [item])

    assert all(state[field][0].evidence_classification == "current" for field in updates)
    assert state["historical_evidence"] == []


def test_parallel_evidence_merge_is_idempotent_and_preserves_updates():
    log_item = evidence("same-id", "application_logs")
    metric_item = evidence("metric-id", "service_metrics")
    first_branch = merge_by_id([], [log_item])
    second_branch = merge_by_id([], [metric_item])

    merged = merge_by_id(first_branch, second_branch)
    retried = merge_by_id(merged, [log_item])

    assert [item.evidence_id for item in merged] == ["same-id", "metric-id"]
    assert [item.evidence_id for item in retried] == ["same-id", "metric-id"]
    assert retried[0] is log_item


def test_parallel_shared_analysis_lists_merge_without_overwriting():
    observation_a = AgentObservation(
        observation_id="obs-a", agent_name="rag", description="Historical observation."
    )
    observation_b = AgentObservation(
        observation_id="obs-b", agent_name="logs", description="Current observation."
    )
    merged = merge_by_id([observation_a], [observation_b])

    gap_a = EvidenceGap(gap_id="gap-a", description="Metrics are unavailable.")
    gap_b = EvidenceGap(gap_id="gap-b", description="No direct trace data.")
    gaps = merge_by_id([gap_a], [gap_b])

    cause_a = RootCauseFinding(
        finding_id="cause-a",
        probable_cause="Database pressure",
        confidence=0.6,
        explanation="Historical comparison.",
    )
    cause_b = RootCauseFinding(
        finding_id="cause-b",
        probable_cause="Client regression",
        confidence=0.4,
        explanation="Recent logs.",
    )
    causes = merge_by_id([cause_a], [cause_b])

    recommendation = Recommendation(
        recommendation_id="rec-1",
        action="Inspect database health.",
        rationale="Check current evidence.",
        priority="medium",
        expected_outcome="Confirm resource status.",
    )
    recommendations = merge_by_id([], [recommendation])

    assert [item.observation_id for item in merged] == ["obs-a", "obs-b"]
    assert [item.gap_id for item in gaps] == ["gap-a", "gap-b"]
    assert [item.finding_id for item in causes] == ["cause-a", "cause-b"]
    assert recommendations == [recommendation]


def test_empty_evidence_updates_are_neutral():
    existing = [evidence("ev-1", "prometheus")]

    assert merge_by_id(existing, []) == existing
    assert merge_external_records([{"chunk_id": "c1"}], []) == [{"chunk_id": "c1"}]


def test_errors_and_warnings_merge_uniquely():
    state = create_initial_state(IncidentRequest(description="Current incident"))
    state["errors"] = merge_unique_strings(state["errors"], ["timeout"])
    state["errors"] = merge_unique_strings(state["errors"], ["timeout"])
    state["warnings"] = merge_unique_strings(state["warnings"], ["No Grafana data"])

    assert state["errors"] == ["timeout"]
    assert state["warnings"] == ["No Grafana data"]
    assert merge_unique_strings(["timeout"], ["timeout", "missing metric"]) == [
        "timeout",
        "missing metric",
    ]


def test_external_rag_match_retry_does_not_duplicate():
    one = {"chunk_id": "chunk-1", "text": "first"}
    updated = {"chunk_id": "chunk-1", "text": "revised"}

    merged = merge_external_records([], [one, {"chunk_id": "chunk-2"}])
    merged = merge_external_records(merged, [updated])

    assert len(merged) == 2
    assert merged[0]["text"] == "revised"


def test_state_and_schema_import_compatibility():
    from app.graph.state import InvestigationState as StateType
    from app.schemas.incident import IncidentRequest as RequestModel

    assert StateType is InvestigationState
    assert RequestModel(description="Import test").description == "Import test"
