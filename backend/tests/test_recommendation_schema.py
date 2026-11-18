import pytest
from pydantic import ValidationError

from app.schemas.evidence import Evidence
from app.schemas.recommendations import Recommendation, RecommendationResult


def _recommendation(
    *,
    category: str = "corrective",
    risk: str = "medium",
    approval: bool = True,
    evidence_ids: list[str] | None = None,
    finding_ids: list[str] | None = None,
    verification_steps: list[str] | None = None,
    recommendation_id: str = "rec-1",
) -> dict:
    return {
        "recommendation_id": recommendation_id,
        "title": "Investigate the supported service failure",
        "description": "Review the affected service behavior and stabilize it after confirmation.",
        "category": category,
        "priority": "high",
        "priority_rationale": "It directly addresses the active service impact.",
        "urgency": "immediate",
        "rationale": "The RCA finding identifies this service failure.",
        "contradiction_explanation": None,
        "supporting_evidence_ids": evidence_ids or ["e-current"],
        "related_finding_ids": finding_ids or ["finding-1"],
        "affected_services": ["checkout"],
        "expected_impact": "Service health should improve if the finding is confirmed.",
        "implementation_risk": risk,
        "implementation_effort": "medium",
        "prerequisites": ["Confirm the observed condition."],
        "verification_steps": verification_steps or ["Check service health and error trends."],
        "rollback_considerations": ["Revert the change if service health worsens."],
        "confidence": 0.8,
        "requires_human_approval": approval,
    }


def _context():
    return {
        "evidence_by_id": {
            "e-current": Evidence(
                evidence_id="e-current",
                source_type="application_logs",
                source_name="log",
                description="Current checkout errors",
                service="checkout",
            ),
            "e-historical": Evidence(
                evidence_id="e-historical",
                source_type="historical_rag",
                source_name="RAG",
                description="Prior incident precedent",
            ),
        },
        "finding_ids": {"finding-1"},
    }


@pytest.mark.parametrize("category", ["corrective", "preventive", "diagnostic"])
def test_each_recommendation_category_is_valid(category: str):
    item = _recommendation(category=category)
    if category != "corrective":
        item["urgency"] = "planned"
    recommendation = Recommendation.model_validate(item)
    assert recommendation.category == category


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("confidence", 1.1),
        ("category", "remediation"),
        ("priority", "urgent"),
        ("verification_steps", []),
    ],
)
def test_invalid_recommendation_fields_are_rejected(field: str, value):
    item = _recommendation()
    item[field] = value
    with pytest.raises(ValidationError):
        Recommendation.model_validate(item)


def test_high_risk_recommendation_requires_human_approval():
    with pytest.raises(ValidationError, match="require human approval"):
        Recommendation.model_validate(_recommendation(risk="high", approval=False))


@pytest.mark.parametrize(
    "description",
    [
        "Restart the checkout service after confirming the failure.",
        "Change the production database connection pool setting.",
        "Scale the deployment after review.",
        "Deploy a configuration change after approval.",
    ],
)
def test_disruptive_actions_require_human_approval(description: str):
    item = _recommendation(category="diagnostic", approval=False)
    item["description"] = description
    with pytest.raises(ValidationError, match="human approval"):
        Recommendation.model_validate(item)


def test_read_only_diagnostic_does_not_require_approval_based_on_priority():
    item = _recommendation(category="diagnostic", approval=False)
    item["description"] = "Read the service logs and compare error patterns."
    item["priority"] = "critical"
    recommendation = Recommendation.model_validate(item)
    assert recommendation.requires_human_approval is False


def test_duplicate_ids_and_unknown_references_are_rejected():
    duplicate_result = {
        "status": "completed",
        "recommendations": [
            _recommendation(recommendation_id="duplicate"),
            _recommendation(category="preventive", recommendation_id="duplicate"),
        ],
        "overall_summary": "Recommendations available.",
    }
    with pytest.raises(ValidationError, match="unique"):
        RecommendationResult.model_validate(duplicate_result, context=_context())

    unknown_evidence = _recommendation(evidence_ids=["not-real"])
    with pytest.raises(ValidationError, match="Unknown evidence IDs"):
        RecommendationResult.model_validate(
            {
                "status": "completed",
                "recommendations": [unknown_evidence],
                "overall_summary": "Recommendations available.",
            },
            context=_context(),
        )

    unknown_finding = _recommendation(finding_ids=["not-real"])
    with pytest.raises(ValidationError, match="Unknown RCA finding IDs"):
        RecommendationResult.model_validate(
            {
                "status": "completed",
                "recommendations": [unknown_finding],
                "overall_summary": "Recommendations available.",
            },
            context=_context(),
        )


def test_evidence_must_be_related_to_cited_finding():
    with pytest.raises(ValidationError, match="must support its related RCA finding"):
        RecommendationResult.model_validate(
            {
                "status": "completed",
                "recommendations": [_recommendation(evidence_ids=["e-current"])],
                "overall_summary": "Recommendations available.",
            },
            context={
                **_context(),
                "finding_evidence": {"finding-1": {"another-evidence-id"}},
            },
        )


def test_historical_evidence_cannot_be_the_only_basis_for_correction():
    item = _recommendation(evidence_ids=["e-historical"])
    with pytest.raises(ValidationError, match="current operational evidence"):
        RecommendationResult.model_validate(
            {
                "status": "completed",
                "recommendations": [item],
                "overall_summary": "Recommendations available.",
            },
            context=_context(),
        )


def test_action_counts_are_derived_and_consistent():
    corrective = _recommendation()
    preventive = _recommendation(category="preventive", recommendation_id="rec-2")
    result = RecommendationResult.model_validate(
        {
            "status": "completed",
            "recommendations": [corrective, preventive],
            "overall_summary": "Corrective and preventive actions.",
        },
        context=_context(),
    )
    assert result.corrective_action_count == 1
    assert result.preventive_action_count == 1
    assert result.diagnostic_action_count == 0
