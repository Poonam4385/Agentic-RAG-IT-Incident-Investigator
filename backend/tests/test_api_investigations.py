from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.api import InvestigationResponse
from app.schemas.investigation_report import InvestigationReport
from app.schemas.supervisor import SupervisorDecision
from app.services.investigation_service import InvestigationService


def _report(incident_id: str | None, status: str = "completed"):
    return InvestigationReport(
        incident_id=incident_id,
        incident_summary="Synthetic checkout investigation.",
        investigation_status="partial" if status == "partial" else "completed",
        report_status=status,
        limitations=["Synthetic workflow used for API verification."],
        warnings=["External services were not queried."],
    )


def _state(incident_id: str | None, status: str = "completed"):
    return {
        "investigation_report": _report(incident_id, status),
        "supervisor_decision": SupervisorDecision(
            status="needs_more_evidence",
            summary="The synthetic result requires more evidence.",
            evidence_ids=[],
        ),
    }


class MockWorkflow:
    def __init__(
        self,
        *,
        failure: Exception | None = None,
        omit_report=False,
        status="completed",
    ):
        self.failure = failure
        self.omit_report = omit_report
        self.status = status
        self.calls = []

    async def __call__(self, incident, *, config, include_rca):
        self.calls.append(
            {
                "incident": incident,
                "config": config,
                "include_rca": include_rca,
            }
        )
        if self.failure:
            raise self.failure
        if self.omit_report:
            return {"supervisor_decision": None}
        return _state(incident.incident_id, self.status)


def _client(workflow):
    return TestClient(
        create_app(investigation_service=InvestigationService(workflow))
    )


def _payload(incident_id="INC-API-1"):
    return {
        "incident_id": incident_id,
        "description": "Checkout requests are failing.",
        "affected_service": "checkout",
        "environment": "test",
        "severity": "high",
        "additional_context": {"source": "synthetic-test"},
    }


def test_success_returns_validated_complete_report_and_invokes_once():
    workflow = MockWorkflow()
    client = _client(workflow)

    response = client.post("/api/v1/investigations", json=_payload())

    assert response.status_code == 200
    result = InvestigationResponse.model_validate(response.json())
    assert result.report.incident_id == "INC-API-1"
    assert result.report.report_status == "completed"
    assert result.supervisor_decision.status == "needs_more_evidence"
    assert result.warnings == result.report.warnings
    assert result.limitations == result.report.limitations
    assert len(workflow.calls) == 1
    assert workflow.calls[0]["include_rca"] is True
    assert workflow.calls[0]["config"]["metadata"]["correlation_id"] == result.investigation_id
    assert response.headers["x-correlation-id"] == result.investigation_id


def test_partial_investigation_returns_available_report():
    workflow = MockWorkflow(status="partial")
    client = _client(workflow)
    response = client.post("/api/v1/investigations", json=_payload())

    assert response.status_code == 200
    result = InvestigationResponse.model_validate(response.json())
    assert result.status == "partial"
    assert result.report.report_status == "partial"


def test_invalid_incident_request_returns_safe_422_without_running_workflow():
    workflow = MockWorkflow()
    client = _client(workflow)

    response = client.post(
        "/api/v1/investigations",
        json={"description": " ", "API_KEY": "test-secret-value"},
    )

    assert response.status_code == 422
    assert "test-secret-value" not in response.text
    assert "test-secret-value" not in str(response.json())
    assert workflow.calls == []


def test_missing_report_returns_controlled_safe_error():
    client = _client(MockWorkflow(omit_report=True))

    response = client.post("/api/v1/investigations", json=_payload())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "report_missing"
    assert "traceback" not in response.text.lower()


def test_workflow_exception_does_not_expose_exception_details():
    client = _client(
        MockWorkflow(failure=RuntimeError("secret-token-should-not-leak"))
    )

    response = client.post("/api/v1/investigations", json=_payload())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "workflow_failed"
    assert "secret-token-should-not-leak" not in response.text
    assert "traceback" not in response.text.lower()


def test_separate_requests_receive_independent_ids_and_incident_metadata():
    workflow = MockWorkflow()
    client = _client(workflow)

    first = client.post("/api/v1/investigations", json=_payload("INC-FIRST"))
    second = client.post("/api/v1/investigations", json=_payload("INC-SECOND"))

    assert first.status_code == second.status_code == 200
    first_result = InvestigationResponse.model_validate(first.json())
    second_result = InvestigationResponse.model_validate(second.json())
    assert first_result.investigation_id != second_result.investigation_id
    assert first_result.incident_metadata.incident_id == "INC-FIRST"
    assert second_result.incident_metadata.incident_id == "INC-SECOND"
    assert first_result.report.incident_id == "INC-FIRST"
    assert second_result.report.incident_id == "INC-SECOND"
    assert len(workflow.calls) == 2
