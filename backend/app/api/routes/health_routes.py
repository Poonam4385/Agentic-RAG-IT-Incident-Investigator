"""Liveness and safe application-readiness endpoints."""

from fastapi import APIRouter

from app.config import API_VERSION, APP_NAME
from app.schemas.api import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report that the API process is responsive."""
    return HealthResponse(
        status="ok",
        application=APP_NAME,
        api_version=API_VERSION,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness() -> ReadinessResponse:
    """Report application readiness without probing external infrastructure."""
    return ReadinessResponse(
        status="ready",
        application=APP_NAME,
        checks={"application": "ready"},
    )