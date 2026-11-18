import asyncio

import pytest

from app.agents.recommendation_agent import RecommendationAgent
from app.graph.state import create_initial_state
from app.schemas import Evidence, IncidentRequest
from app.schemas.rca import RCAFinding, RCAHypothesis, RCAResult


def _recommendation(
    recommendation_id: str,
    category: str,
    *,
    evidence_ids: list[str] | None = None,
    focus: str = "error pattern",
) -> dict:
    action = {
        "corrective": f"Inspect the current {focus} and stabilize only after confirming the supported failure.",
        "preventive": f"Add regression coverage and alert review for the {focus}.",
        "diagnostic": f"Compare the {focus} with affected services and dependency signals.",
    }[category]
    return {
        "recommendation_id": recommendation_id,
        "title": f"{category.title()} action for {focus}",
        "description": action,
        "category": category,
        "priority": "high" if category == "corrective" else "medium",
        "priority_rationale": "Priority reflects the active service impact and implementation risk.",
        "urgency": "immediate" if category == "corrective" else "planned",
        "rationale": f"This action addresses the validated RCA finding about {focus}.",
        "contradiction_explanation": None,
        "supporting_evidence_ids": evidence_ids or ["log-1"],
        "related_finding_ids": ["finding-1"],
        "affected_services": ["checkout"],
        "expected_impact": f"The action should improve stability related to the {focus} if confirmed.",
        "implementation_risk": "medium",
        "implementation_effort": "medium",
        "prerequisites": ["Confirm the observed signal."],
        "verification_steps": ["Review service health and error trends after the action."],
        "rollback_considerations": ["Revert the change if the service degrades."],
        "confidence": 0.78,
        "requires_human_approval": category == "corrective",
    }


class FakeStructuredModel:
    def __init__(self, response):
        self.response = response
        self.schema = None
        self.prompt = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    async def ainvoke(self, prompt):
        self.prompt = prompt
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _state(*, rca_status: str = "evidence_found"):
    state = create_initial_state(
        IncidentRequest(
            incident_id="INC-700",
            description="Checkout error rate increased.",
            affected_service="checkout",
            environment="production",
            severity="high",
        )
    )
    state["log_evidence"] = [
        Evidence(
            evidence_id="log-1",
            source_type="application_logs",
            source_name="Log MCP",
            description="Checkout requests began returning errors.",
            service="checkout",
            severity="error",
        )
    ]
    state["historical_evidence"] = [
        Evidence(
            evidence_id="history-1",
            source_type="historical_rag",
            source_name="Historical RAG",
            description="A previous incident involved a similar error pattern.",
        )
    ]
    finding = RCAFinding(
        finding_id="finding-1",
        summary="Current checkout errors are present.",
        root_cause="The checkout service is degraded.",
        affected_services=["checkout"],
        contributing_factors=["Increased request errors"],
        supporting_evidence_ids=["log-1"],
        contradicting_evidence_ids=[],
        confidence=0.72,
        confidence_explanation="One current source supports the finding.",
        causal_reasoning="The log evidence supports service degradation.",
    )
    state["rca_result"] = RCAResult(
        status=rca_status,
        incident_summary="Checkout errors increased.",
        primary_finding=finding if rca_status != "insufficient_evidence" else None,
        alternative_hypotheses=[],
        timeline=[],
        verified_facts=["Checkout errors are present."],
        hypotheses=[
            RCAHypothesis(
                hypothesis_id="hypothesis-1",
                description="Historical context resembles a previous incident.",
                supporting_evidence_ids=["history-1"],
                contradicting_evidence_ids=[],
                confidence=0.3,
                status="plausible",
            )
        ],
        evidence_gaps=["No dependency latency data was available."],
        unresolved_conflicts=["Metrics were not available."],
        overall_confidence=0.72 if rca_status != "insufficient_evidence" else 0.0,
        confidence_explanation="Confidence is limited by missing telemetry.",
        analysis_summary="Current errors are observed; dependency cause remains uncertain.",
    )
    return state


def _model_response(focus: str = "error pattern"):
    return {
        "status": "completed",
        "recommendations": [
            _recommendation("rec-corrective", "corrective", focus=focus),
            _recommendation("rec-preventive", "preventive", focus=focus),
            _recommendation("rec-diagnostic", "diagnostic", focus=focus),
        ],
        "overall_summary": "Actions address the supported finding and remaining uncertainty.",
        "source_rca_finding_ids": ["finding-1"],
        "evidence_gaps": ["No dependency latency data was available."],
        "warnings": ["Verify the suspected service behavior before disruptive changes."],
    }


def test_valid_rca_produces_grounded_separate_recommendation_categories():
    model = FakeStructuredModel(_model_response())
    state = _state()
    result = asyncio.run(RecommendationAgent(model).run(state))
    recommendation_result = result["recommendation_result"]

    assert recommendation_result.status == "completed"
    assert {item.category for item in recommendation_result.recommendations} == {
        "corrective",
        "preventive",
        "diagnostic",
    }
    assert all(
        item.related_finding_ids == ["finding-1"]
        for item in recommendation_result.recommendations
    )
    assert all(
        set(item.supporting_evidence_ids) <= {"log-1", "history-1"}
        for item in recommendation_result.recommendations
    )
    assert "historical_context_only" in str(model.prompt)
    assert "do not invent" in str(model.prompt).lower()
    assert recommendation_result.evidence_gaps == ["No dependency latency data was available."]


def test_missing_and_insufficient_rca_do_not_produce_actions():
    missing_state = _state()
    missing_state["rca_result"] = None
    missing = asyncio.run(RecommendationAgent().run(missing_state))
    assert missing["recommendation_result"].status == "skipped"
    assert missing["recommendation_result"].recommendations == []

    insufficient = asyncio.run(
        RecommendationAgent().run(_state(rca_status="insufficient_evidence"))
    )
    assert insufficient["recommendation_result"].status == "insufficient_evidence"
    assert insufficient["recommendation_result"].recommendations == []


def test_unknown_evidence_reference_is_rejected_safely():
    response = _model_response()
    response["recommendations"][0]["supporting_evidence_ids"] = ["not-in-state"]
    result = asyncio.run(RecommendationAgent(FakeStructuredModel(response)).run(_state()))
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []
    assert result["errors"]


def test_model_failure_returns_typed_safe_result_without_actions():
    result = asyncio.run(
        RecommendationAgent(FakeStructuredModel(RuntimeError("private model detail"))).run(
            _state()
        )
    )
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []
    assert "RuntimeError" in result["errors"][0]
    assert "private model detail" not in result["errors"][0]


def test_historical_only_support_cannot_justify_a_current_corrective_action():
    state = _state()
    rca = state["rca_result"]
    rca.primary_finding.supporting_evidence_ids = ["history-1"]
    result = asyncio.run(RecommendationAgent(FakeStructuredModel(_model_response())).run(state))
    assert result["recommendation_result"].status == "insufficient_evidence"
    assert result["recommendation_result"].recommendations == []


def test_model_timeout_returns_safe_failed_result():
    class SlowModel(FakeStructuredModel):
        async def ainvoke(self, _prompt):
            await asyncio.sleep(0.1)

    result = asyncio.run(
        RecommendationAgent(
            SlowModel(_model_response()),
            llm_timeout_seconds=0.001,
        ).run(_state())
    )
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []
    assert "TimeoutError" in result["errors"][0]


def test_invalid_structured_output_fails_without_fabricated_recommendations():
    response = _model_response()
    response["recommendations"][0]["verification_steps"] = []
    result = asyncio.run(RecommendationAgent(FakeStructuredModel(response)).run(_state()))
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []
    assert result["errors"]


def test_prompt_includes_validated_finding_evidence_conflicts_gaps_and_history():
    model = FakeStructuredModel(_model_response())
    state = _state()
    result = asyncio.run(RecommendationAgent(model).run(state))
    assert result["recommendation_result"].status == "completed"
    prompt = str(model.prompt)
    for expected in (
        "validated_primary_finding",
        "current_operational_evidence",
        "historical_context_only",
        "evidence_gaps",
        "contradicting_evidence",
        "Metrics were not available.",
    ):
        assert expected in prompt


def test_recommendations_cannot_cite_state_evidence_unrelated_to_the_finding():
    state = _state()
    state["metrics_evidence"] = [
        Evidence(
            evidence_id="unrelated-metric",
            source_type="service_metrics",
            source_name="Metrics",
            description="Unrelated metric.",
        )
    ]
    response = _model_response()
    response["recommendations"][1]["supporting_evidence_ids"] = ["unrelated-metric"]
    result = asyncio.run(RecommendationAgent(FakeStructuredModel(response)).run(state))
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []


@pytest.mark.parametrize(
    ("domain", "root_cause", "evidence_description", "focus"),
    [
        (
            "database_connections",
            "Database connection exhaustion affected checkout.",
            "Connection pool acquisition failures were observed.",
            "database connection pool",
        ),
        (
            "cpu_saturation",
            "CPU saturation caused service degradation.",
            "CPU utilization was elevated.",
            "CPU utilization",
        ),
        (
            "memory_growth",
            "A memory leak caused memory growth.",
            "Memory growth was observed.",
            "memory growth",
        ),
        (
            "api_timeout",
            "API request timeouts followed downstream latency.",
            "Downstream API timeout errors were observed.",
            "API timeout",
        ),
    ],
)
def test_domain_specific_recommendation_prompts(
    domain, root_cause, evidence_description, focus
):
    state = _state()
    finding = state["rca_result"].primary_finding
    finding.root_cause = root_cause
    finding.summary = root_cause
    state["log_evidence"][0].description = evidence_description
    model = FakeStructuredModel(_model_response(focus=focus))

    result = asyncio.run(RecommendationAgent(model).run(state))
    assert result["recommendation_result"].status == "completed"
    prompt_json = str(model.prompt)
    assert domain in prompt_json
    assert focus.lower() in prompt_json.lower()


def test_database_guidance_covers_pool_acquisition_and_connection_limits():
    state = _state()
    finding = state["rca_result"].primary_finding
    finding.root_cause = "Database connection exhaustion affected checkout."
    finding.summary = finding.root_cause
    state["log_evidence"][0].description = "Connection pool acquisition failures were observed."
    guidance = RecommendationAgent._action_guidance(
        finding, state["log_evidence"]
    )["database_connections"]
    assert "connection-pool utilization" in guidance["preventive"]
    assert "acquisition latency" in guidance["preventive"]
    assert "connection limits" in guidance["diagnostic"]


def test_unsupported_numeric_threshold_fails_safely():
    response = _model_response()
    response["recommendations"][0]["description"] = (
        "Keep the error rate below 1% by changing service settings."
    )
    result = asyncio.run(RecommendationAgent(FakeStructuredModel(response)).run(_state()))
    assert result["recommendation_result"].status == "failed"
    assert result["recommendation_result"].recommendations == []
    assert "ValueError" in result["errors"][0]
