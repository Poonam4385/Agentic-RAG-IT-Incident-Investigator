import asyncio

import pytest

from app.schemas import IncidentRequest
from app.schemas.investigation_report import InvestigationReport
from app.services.investigation_service import (
    InvestigationReportMissingError,
    InvestigationService,
    InvestigationWorkflowError,
    InvalidInvestigationResultError,
)


def _request():
    return IncidentRequest(
        incident_id="INC-SERVICE",
        description="Synthetic service test incident.",
    )


def _report():
    return InvestigationReport(
        incident_id="INC-SERVICE",
        incident_summary="Synthetic service test incident.",
        investigation_status="partial",
        report_status="partial",
    )


def test_service_invokes_public_async_workflow_once_with_full_graph_enabled():
    calls = []

    async def workflow(incident, *, config, include_rca):
        calls.append((incident, config, include_rca))
        return {"investigation_report": _report()}

    result = asyncio.run(
        InvestigationService(workflow).investigate(
            _request(), investigation_id="correlation-1"
        )
    )

    assert len(calls) == 1
    assert calls[0][0] == _request()
    assert calls[0][2] is True
    assert calls[0][1]["configurable"]["thread_id"] == "correlation-1"
    assert result.status == "partial"
    assert result.report.report_status == "partial"


def test_service_uses_final_report_compatibility_field():
    async def workflow(incident, *, config, include_rca):
        return {"final_report": _report()}

    result = asyncio.run(
        InvestigationService(workflow).investigate(
            _request(), investigation_id="correlation-2"
        )
    )

    assert result.report.incident_id == "INC-SERVICE"


def test_service_rejects_missing_report():
    async def workflow(incident, *, config, include_rca):
        return {"investigation_report": None, "final_report": None}

    with pytest.raises(InvestigationReportMissingError):
        asyncio.run(
            InvestigationService(workflow).investigate(
                _request(), investigation_id="correlation-3"
            )
        )


def test_service_hides_workflow_exception_text():
    async def workflow(incident, *, config, include_rca):
        raise RuntimeError("sensitive exception text")

    with pytest.raises(InvestigationWorkflowError) as error:
        asyncio.run(
            InvestigationService(workflow).investigate(
                _request(), investigation_id="correlation-4"
            )
        )

    assert "sensitive exception text" not in str(error.value)


def test_service_rejects_invalid_report_data():
    async def workflow(incident, *, config, include_rca):
        return {"investigation_report": {"report_status": "not-a-status"}}

    with pytest.raises(InvalidInvestigationResultError) as error:
        asyncio.run(
            InvestigationService(workflow).investigate(
                _request(), investigation_id="correlation-5"
            )
        )

    assert "sensitive" not in str(error.value)
