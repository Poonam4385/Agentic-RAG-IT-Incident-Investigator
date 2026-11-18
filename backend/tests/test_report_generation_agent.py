import asyncio

from app.agents.report_generation_agent import ReportGenerationAgent
from app.schemas import Evidence
from app.schemas.rca import (
    RCAFinding,
    RCAHypothesis,
    RCATimelineEvent,
    RCAResult,
)
from app.schemas.recommendations import Recommendation, RecommendationResult
from app.schemas.supervisor import SupervisorDecision


class MockStructuredModel:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.prompt = None

    async def ainvoke(self, prompt):
        self.prompt = prompt
        if self.error:
            raise self.error
        return self.response


class MockChatModel:
    def __init__(self, response=None, error: Exception | None = None):
        self.structured = MockStructuredModel(response, error)

    def with_structured_output(self, schema):
        assert schema.__name__ == "_ReportNarrative"
        return self.structured


def _recommendation_result():
    common = {
        "supporting_evidence_ids": ["log-1"],
        "related_finding_ids": ["finding-1"],
        "expected_impact": "Clarify the observed database issue.",
        "implementation_risk": "low",
        "implementation_effort": "low",
        "verification_steps": ["Compare the relevant service observations."],
        "confidence": 0.6,
        "affected_services": ["checkout"],
    }
    return RecommendationResult(
        status="completed",
        incident_id="INC-1",
        overall_summary="Advisory follow-up actions are available.",
        recommendations=[
            Recommendation(
                recommendation_id="rec-corrective",
                title="Investigate the database symptoms",
                description="Review the current database evidence.",
                category="corrective",
                priority="medium",
                priority_rationale="The current evidence warrants review.",
                urgency="planned",
                rationale="The RCA identifies database symptoms.",
                prerequisites=[],
                rollback_considerations=[],
                requires_human_approval=True,
                **common,
            ),
            Recommendation(
                recommendation_id="rec-preventive",
                title="Review database monitoring",
                description="Review service-level monitoring coverage.",
                category="preventive",
                priority="low",
                priority_rationale="Monitoring can help identify recurrence.",
                urgency="planned",
                rationale="The finding is database-related.",
                requires_human_approval=False,
                **common,
            ),
            Recommendation(
                recommendation_id="rec-diagnostic",
                title="Compare database observations",
                description="Compare current observations around the incident.",
                category="diagnostic",
                priority="medium",
                priority_rationale="Further diagnosis can resolve uncertainty.",
                urgency="planned",
                rationale="The RCA records uncertainty.",
                requires_human_approval=False,
                **common,
            ),
        ],
    )


def _state():
    evidence = Evidence(
        evidence_id="log-1",
        source_type="application_logs",
        source_name="log-search",
        description="Checkout has errors consistent with database connection issues.",
        observed_at="2026-03-01T10:00:00Z",
        service="checkout",
    )
    rca = RCAResult(
        status="evidence_found",
        incident_summary="Checkout database errors were reported.",
        primary_finding=RCAFinding(
            finding_id="finding-1",
            summary="Current checkout evidence indicates database connection pressure.",
            root_cause="Database connection pressure is a probable cause.",
            affected_services=["checkout"],
            supporting_evidence_ids=["log-1"],
            confidence=0.72,
            confidence_explanation="One current source supports the finding.",
            causal_reasoning="The current log evidence reports database connection symptoms.",
        ),
        timeline=[
            RCATimelineEvent(
                event_id="event-1",
                timestamp="2026-03-01T10:00:00Z",
                source="log-search",
                description="Checkout errors were observed.",
                evidence_ids=["log-1"],
                event_type="observation",
            )
        ],
        overall_confidence=0.72,
        confidence_explanation="Limited current evidence.",
        analysis_summary="Current log evidence indicates a probable database issue.",
    )
    return {
        "incident_id": "INC-1",
        "incident_description": "Checkout has increased errors.",
        "affected_service": "checkout",
        "environment": "production",
        "severity": "high",
        "start_time": None,
        "end_time": None,
        "additional_context": {},
        "investigation_status": "success",
        "current_stage": "recommendations_generated",
        "execution_metadata": {},
        "consolidated_evidence": [evidence],
        "historical_evidence": [],
        "log_evidence": [evidence],
        "metrics_evidence": [],
        "prometheus_evidence": [],
        "grafana_evidence": [],
        "observations": [],
        "rag_observations": [],
        "evidence_gaps": [],
        "errors": [],
        "warnings": [],
        "rca_result": rca,
        "recommendation_result": _recommendation_result(),
    }


def _narrative(**updates):
    value = {
        "executive_summary": "Checkout errors may be related to database connections.",
        "outcome": "The probable cause remains subject to verification.",
        "evidence_ids": ["log-1"],
        "finding_ids": ["finding-1"],
        "recommendation_ids": [
            "rec-corrective",
            "rec-preventive",
            "rec-diagnostic",
        ],
    }
    value.update(updates)
    return value


def test_report_uses_validated_sources_and_structured_narrative():
    model = MockChatModel(_narrative())
    state = _state()

    result = asyncio.run(ReportGenerationAgent(model).run(state))
    report = result["investigation_report"]

    assert result["final_report"] is report
    assert report.report_status == "completed"
    assert report.root_cause_analysis.primary_finding_id == "finding-1"
    assert report.recommendation_sections.corrective_actions[0].recommendation_id == "rec-corrective"
    assert report.recommendation_sections.preventive_actions[0].recommendation_id == "rec-preventive"
    assert report.recommendation_sections.diagnostic_actions[0].recommendation_id == "rec-diagnostic"
    assert report.timeline[0].evidence_ids == ["log-1"]
    assert report.evidence_references[0].source_classification == "current"
    assert report.executive_summary.description == _narrative()["executive_summary"]


def test_recommendations_are_preserved_without_mutating_source_result():
    state = _state()
    original_recommendations = state["recommendation_result"].model_dump(
        mode="json"
    )
    model = MockChatModel(_narrative())

    report = asyncio.run(ReportGenerationAgent(model).run(state))[
        "investigation_report"
    ]

    reported_recommendations = [
        item.model_dump(mode="json")
        for item in report.recommendation_sections.all_recommendations()
    ]
    assert reported_recommendations == original_recommendations["recommendations"]
    assert (
        state["recommendation_result"].model_dump(mode="json")
        == original_recommendations
    )


def test_supervisor_decision_is_validated_and_included_in_report_metadata():
    state = _state()
    state["supervisor_decision"] = SupervisorDecision(
        status="ready_for_rca",
        summary="Current evidence is sufficient for RCA.",
        evidence_ids=["log-1"],
        requires_rca=True,
    )
    model = MockChatModel(_narrative())

    report = asyncio.run(ReportGenerationAgent(model).run(state))[
        "investigation_report"
    ]

    assert report.investigation_metadata["supervisor_status"] == "ready_for_rca"
    assert (
        report.investigation_metadata["supervisor_summary"]
        == "Current evidence is sufficient for RCA."
    )


def test_invalid_supervisor_evidence_reference_is_omitted_and_warned():
    state = _state()
    state["supervisor_decision"] = SupervisorDecision(
        status="ready_for_rca",
        summary="Decision references unavailable evidence.",
        evidence_ids=["missing-evidence"],
        requires_rca=True,
    )
    model = MockChatModel(_narrative())

    result = asyncio.run(ReportGenerationAgent(model).run(state))

    assert result["investigation_report"].report_status == "partial"
    assert result["investigation_report"].investigation_metadata["supervisor_status"] is None
    assert any("unknown evidence" in item for item in result["warnings"])


def test_report_is_partial_when_rca_or_recommendations_are_unavailable():
    state = _state()
    state["rca_result"] = None
    state["recommendation_result"] = None
    model = MockChatModel(
        _narrative(
            finding_ids=[],
            recommendation_ids=[],
            outcome="No validated root cause is available.",
        )
    )

    result = asyncio.run(ReportGenerationAgent(model).run(state))

    assert result["investigation_report"].report_status == "partial"
    assert result["investigation_report"].root_cause_analysis.findings == []
    assert result["investigation_report"].recommendation_sections.unavailable_reason


def test_failed_rca_finding_is_not_exposed_as_a_report_reference():
    state = _state()
    state["rca_result"] = state["rca_result"].model_copy(
        update={
            "status": "failed",
            "timeline": [
                RCATimelineEvent(
                    event_id="failed-event",
                    timestamp="2026-03-01T10:00:00Z",
                    source="failed RCA",
                    description="Unvalidated event.",
                    evidence_ids=["log-1"],
                    event_type="observation",
                )
            ],
            "alternative_hypotheses": [
                RCAHypothesis(
                    hypothesis_id="failed-hypothesis",
                    description="Unvalidated alternative.",
                    supporting_evidence_ids=["log-1"],
                    confidence=0.5,
                    status="plausible",
                )
            ],
        }
    )
    state["recommendation_result"] = None

    result = asyncio.run(ReportGenerationAgent().run(state))
    report = result["investigation_report"]

    assert report.report_status == "partial"
    assert report.root_cause_analysis.primary_finding_id is None
    assert report.root_cause_analysis.findings == []
    assert report.root_cause_analysis.alternative_hypotheses == []
    assert report.root_cause is None
    assert all(not event.event_id.startswith("rca:") for event in report.timeline)
    assert all(
        reference.associated_finding_ids == []
        for reference in report.evidence_references
    )


def test_historical_evidence_is_context_only():
    state = _state()
    state["rca_result"] = None
    state["recommendation_result"] = None
    historical = Evidence(
        evidence_id="history-1",
        source_type="historical_rag",
        source_name="incident-corpus",
        description="A previous incident mentioned a similar service symptom.",
    )
    state["historical_evidence"] = [historical]
    state["consolidated_evidence"] = [historical]
    state["log_evidence"] = []
    model = MockChatModel(
        _narrative(
            evidence_ids=["history-1"],
            finding_ids=[],
            recommendation_ids=[],
            outcome="Historical context is available, but no current cause is established.",
        )
    )

    result = asyncio.run(ReportGenerationAgent(model).run(state))
    report = result["investigation_report"]

    assert report.report_status == "partial"
    assert report.root_cause_analysis.findings == []
    assert report.evidence_references[0].source_classification == "historical"
    assert report.evidence_analysis[0].source_classification == "historical"
    assert model.structured.prompt is None


def test_invalid_narrative_references_fall_back_without_losing_source_data():
    model = MockChatModel(_narrative(evidence_ids=["unknown-evidence"]))
    result = asyncio.run(ReportGenerationAgent(model).run(_state()))

    assert result["investigation_report"].report_status == "partial"
    assert result["investigation_report"].evidence_references[0].evidence_id == "log-1"
    assert any("narrative generation failed" in item for item in result["errors"])


def test_invalid_structured_model_output_uses_deterministic_report():
    model = MockChatModel({"executive_summary": ""})
    result = asyncio.run(ReportGenerationAgent(model).run(_state()))

    assert result["investigation_report"].report_status == "partial"
    assert "Checkout has increased errors." in result["investigation_report"].executive_summary.description
    assert result["investigation_report"].errors


def test_model_timeout_returns_a_typed_partial_report():
    model = MockChatModel(error=TimeoutError())
    result = asyncio.run(
        ReportGenerationAgent(model, llm_timeout_seconds=1).run(_state())
    )

    assert result["investigation_report"].report_status == "partial"
    assert result["investigation_report"].root_cause_analysis.primary_finding_id == "finding-1"
    assert any("TimeoutError" in item for item in result["errors"])


def test_secret_values_are_redacted_from_report_and_model_context():
    state = _state()
    evidence = state["log_evidence"][0].model_copy(
        update={"description": "Failure details token=do-not-disclose"}
    )
    state["log_evidence"] = [evidence]
    state["consolidated_evidence"] = [evidence]
    model = MockChatModel(
        _narrative(
            executive_summary="Operational evidence is present.",
            outcome="Further investigation is required.",
            evidence_ids=["log-1"],
            finding_ids=[],
            recommendation_ids=[],
        )
    )

    result = asyncio.run(ReportGenerationAgent(model).run(state))

    assert "do-not-disclose" not in model.structured.prompt.to_string()
    assert "do-not-disclose" not in result["investigation_report"].evidence_references[0].description
    assert "do-not-disclose" not in result["investigation_report"].evidence_analysis[0].observation_summaries[0]
