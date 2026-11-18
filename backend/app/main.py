"""FastAPI application entry point."""

from __future__ import annotations

import logging
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.dashboard_routes import router as dashboard_router
from app.api.routes.health_routes import router as health_router
from app.api.routes.investigation_routes import router as investigations_router
from app.api.routes.logs_routes import router as logs_router
from app.api.routes.rag_routes import router as rag_router
from app.config import API_VERSION, APP_NAME, get_cors_origins
from app.services.investigation_service import InvestigationServiceError
from app.services.log_service import LogServiceError

logger = logging.getLogger(__name__)


def _correlation_id(request: Request) -> str:
    return getattr(request.state, "correlation_id", "unavailable")


def create_app(*, investigation_service=None, log_service=None) -> FastAPI:
    """Create the API without initializing the investigation graph."""
    application = FastAPI(
        title=APP_NAME,
        version=API_VERSION,
        description="HTTP API for evidence-grounded IT incident investigations.",
    )
    application.state.investigation_service = investigation_service
    application.state.log_service = log_service

    origins = list(dict.fromkeys([*get_cors_origins(), "http://127.0.0.1:5173", "http://localhost:5173"]))
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            expose_headers=["X-Correlation-ID"],
        )

    @application.middleware("http")
    async def add_correlation_id(request: Request, call_next):
        request.state.correlation_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = request.state.correlation_id
        return response

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.info(
            "API request validation failed",
            extra={"correlation_id": _correlation_id(request)},
        )
        details = [
            {
                "location": [str(part) for part in error.get("loc", ())],
                "type": str(error.get("type", "validation_error")),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "request_validation_error",
                    "message": "Request validation failed.",
                    "details": details,
                },
                "correlation_id": _correlation_id(request),
            },
        )

    @application.exception_handler(InvestigationServiceError)
    async def handle_investigation_error(
        request: Request, exc: InvestigationServiceError
    ) -> JSONResponse:
        logger.error(
            "Investigation request failed",
            extra={
                "correlation_id": _correlation_id(request),
                "error_type": exc.__class__.__name__,
            },
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.public_message,
                },
                "correlation_id": _correlation_id(request),
            },
        )

    @application.exception_handler(LogServiceError)
    async def handle_log_service_error(
        request: Request, exc: LogServiceError
    ) -> JSONResponse:
        logger.error(
            "Log query failed",
            extra={
                "correlation_id": _correlation_id(request),
                "error_type": exc.__class__.__name__,
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.public_message,
                },
                "correlation_id": _correlation_id(request),
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error(
            "Unexpected API error",
            extra={
                "correlation_id": _correlation_id(request),
                "error_type": exc.__class__.__name__,
            },
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "The request could not be completed.",
                },
                "correlation_id": _correlation_id(request),
            },
        )

    application.include_router(health_router, prefix="/api/v1")
    application.include_router(investigations_router, prefix="/api/v1")
    application.include_router(logs_router, prefix="/api/v1")
    application.include_router(rag_router, prefix="/api/v1")
    application.include_router(dashboard_router, prefix="/api/v1")
    return application


app = create_app()
