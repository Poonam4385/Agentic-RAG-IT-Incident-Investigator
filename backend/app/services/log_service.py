"""HTTP-independent service for querying the existing local log MCP server."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from app.mcp_client.multi_server_client import MultiServerMCPClient
from app.mcp_client.server_config import SERVER_CONFIGS
from app.schemas.logs import LogQueryResponse


class LogServiceError(Exception):
    """Safe, client-facing failure while querying log data."""

    code = "logs_unavailable"
    public_message = "Log data is temporarily unavailable."
    status_code = 503


class InvalidLogResultError(LogServiceError):
    code = "invalid_log_result"
    public_message = "The log service returned invalid data."
    status_code = 502


def _isoformat(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


class LogService:
    """Query existing local log data through its MCP tool interface."""

    async def query(
        self,
        *,
        service: str | None = None,
        level: str | None = None,
        search: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 200,
    ) -> LogQueryResponse:
        arguments: dict[str, Any] = {
            "limit": limit,
        }
        for key, value in (
            ("service", service),
            ("level", level),
            ("search", search),
            ("start_time", _isoformat(start_time)),
            ("end_time", _isoformat(end_time)),
        ):
            if value is not None:
                arguments[key] = value

        try:
            async with MultiServerMCPClient(
                {"log": SERVER_CONFIGS["log"]}
            ) as client:
                result = await client.call_tool("log", "query_logs", arguments)
        except Exception:
            raise LogServiceError() from None

        if result.get("is_error"):
            raise LogServiceError() from None

        structured = result.get("structured_content")
        data = structured
        if isinstance(structured, dict) and set(structured) == {"result"}:
            data = structured["result"]
        try:
            return LogQueryResponse.model_validate(data)
        except (TypeError, ValueError, ValidationError):
            raise InvalidLogResultError() from None
