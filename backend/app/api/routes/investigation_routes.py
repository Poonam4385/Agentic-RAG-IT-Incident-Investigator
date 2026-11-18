"""Incident investigation endpoint."""

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import get_investigation_service
from app.schemas import IncidentRequest
from app.schemas.api import InvestigationResponse
from app.services.investigation_service import InvestigationService

router = APIRouter(tags=["investigations"])


@router.post(
    "/investigations",
    response_model=InvestigationResponse,
    summary="Investigate an incident",
)
async def investigate_incident(
    incident: IncidentRequest,
    request: Request,
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationResponse:
    """Run the existing investigation workflow and return its structured report."""
    return await service.investigate(
        incident,
        investigation_id=request.state.correlation_id,
    )