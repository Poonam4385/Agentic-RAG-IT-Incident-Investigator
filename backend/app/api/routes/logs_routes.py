"""Filtered application log endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_log_service
from app.schemas.logs import LogQueryResponse
from app.services.log_service import LogService

router = APIRouter(tags=["logs"])


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@router.get(
    "/logs",
    response_model=LogQueryResponse,
    summary="Query application logs",
)
async def query_logs(
    service: str | None = Query(default=None, min_length=1, max_length=128),
    level: str | None = Query(default=None, min_length=1, max_length=32),
    search: str | None = Query(default=None, max_length=256),
    from_time: datetime | None = Query(default=None, alias="from"),
    to_time: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=200, ge=1, le=1000),
    log_service: LogService = Depends(get_log_service),
) -> LogQueryResponse:
    """Return filtered records from the existing local log MCP server."""
    normalized_from = _as_utc(from_time)
    normalized_to = _as_utc(to_time)
    if (
        normalized_from is not None
        and normalized_to is not None
        and normalized_from > normalized_to
    ):
        raise HTTPException(
            status_code=422,
            detail="'from' must be earlier than or equal to 'to'.",
        )
    return await log_service.query(
        service=service,
        level=level,
        search=search,
        start_time=from_time,
        end_time=to_time,
        limit=limit,
    )
