"""FastAPI dependencies."""

from fastapi import Request

from app.services.investigation_service import InvestigationService
from app.services.log_service import LogService


def get_investigation_service(request: Request) -> InvestigationService:
    """Resolve the application-scoped service, creating its lazy default if needed."""
    service = request.app.state.investigation_service
    if service is None:
        service = InvestigationService()
        request.app.state.investigation_service = service
    return service


def get_log_service(request: Request) -> LogService:
    """Resolve the lazy log service without starting an MCP server at app import."""
    service = request.app.state.log_service
    if service is None:
        service = LogService()
        request.app.state.log_service = service
    return service
