"""MCP tools for searching the project's local application logs."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP


DATA_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "logs" / "processed"
DATASET_FILES = ("payment_api_logs.csv", "Apache_log.csv")


def _parse_timestamp(value: str) -> float:
    if "T" in value:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        timestamp = datetime.strptime(value, "%a %b %d %H:%M:%S %Y").replace(
            tzinfo=timezone.utc
        )
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.timestamp()


def _load_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    dataset_details: list[dict[str, Any]] = []

    for filename in DATASET_FILES:
        path = DATA_DIRECTORY / filename
        with path.open(encoding="utf-8-sig", newline="") as log_file:
            reader = csv.DictReader(log_file)
            fields = reader.fieldnames or []
            records = list(reader)

        dataset_details.append(
            {
                "name": filename,
                "format": "CSV",
                "record_count": len(records),
                "fields": fields,
            }
        )
        for record in records:
            timestamp_value = record.get("timestamp") or record.get("Time") or ""
            entries.append(
                {
                    "dataset": filename,
                    "timestamp": _parse_timestamp(timestamp_value),
                    "record": record,
                }
            )

    return entries, dataset_details


_LOG_ENTRIES, _DATASET_DETAILS = _load_datasets()
_AVAILABLE_LEVELS = sorted(
    {
        str(entry["record"].get("level") or entry["record"].get("Level"))
        for entry in _LOG_ENTRIES
        if entry["record"].get("level") or entry["record"].get("Level")
    },
    key=str.casefold,
)


def _recent_entries(entries: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return sorted(entries, key=lambda entry: entry["timestamp"], reverse=True)[
        : max(limit, 0)
    ]


def _format_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {"dataset": entry["dataset"], **entry["record"]}


def _entry_level(entry: dict[str, Any]) -> str:
    return str(entry["record"].get("level") or entry["record"].get("Level") or "")


def _entry_service(entry: dict[str, Any]) -> str:
    record = entry["record"]
    service = record.get("service") or record.get("service_name")
    if service:
        return str(service)
    dataset = Path(entry["dataset"]).stem
    for suffix in ("_logs", "_log"):
        if dataset.casefold().endswith(suffix):
            dataset = dataset[: -len(suffix)]
            break
    return dataset.replace("_", "-").casefold()


def _parse_filter_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.timestamp()


def _query_record(index: int, entry: dict[str, Any]) -> dict[str, Any]:
    record = entry["record"]
    dataset = entry["dataset"]
    identifier = record.get("request_id") or record.get("LineId") or index
    message = (
        record.get("message")
        or record.get("Content")
        or record.get("event")
        or record.get("error_message")
        or ""
    )
    return {
        "id": f"{dataset}:{identifier}",
        "timestamp": datetime.fromtimestamp(
            entry["timestamp"], timezone.utc
        ).isoformat(),
        "level": _entry_level(entry) or "UNKNOWN",
        "service": _entry_service(entry),
        "message": str(message),
        "source": dataset,
        "raw": record.copy(),
    }


mcp = FastMCP("log-mcp-server")


@mcp.tool()
def query_logs(
    service: str | None = None,
    level: str | None = None,
    search: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Query local log datasets with common filters and normalized display fields."""
    start_timestamp = _parse_filter_timestamp(start_time)
    end_timestamp = _parse_filter_timestamp(end_time)
    if (
        start_timestamp is not None
        and end_timestamp is not None
        and start_timestamp > end_timestamp
    ):
        raise ValueError("start_time must not be later than end_time.")

    service_filter = service.casefold() if service else None
    level_filter = level.casefold() if level else None
    search_filter = search.casefold() if search else None
    filtered = []
    for index, entry in enumerate(_LOG_ENTRIES):
        record = entry["record"]
        if service_filter and _entry_service(entry).casefold() != service_filter:
            continue
        if level_filter and _entry_level(entry).casefold() != level_filter:
            continue
        if start_timestamp is not None and entry["timestamp"] < start_timestamp:
            continue
        if end_timestamp is not None and entry["timestamp"] > end_timestamp:
            continue
        if search_filter and search_filter not in " ".join(
            str(value) for value in record.values()
        ).casefold():
            continue
        filtered.append((index, entry))

    filtered.sort(key=lambda item: item[1]["timestamp"], reverse=True)
    safe_limit = max(1, min(limit, 1000))
    services = sorted({_entry_service(entry) for entry in _LOG_ENTRIES})
    return {
        "logs": [
            _query_record(index, entry) for index, entry in filtered[:safe_limit]
        ],
        "total": len(filtered),
        "limit": safe_limit,
        "services": services,
    }


@mcp.tool()
def get_recent_logs(limit: int = 20) -> list[dict[str, Any]]:
    """Return log records ordered from newest to oldest."""
    return [
        _format_entry(entry)
        for entry in _recent_entries(_LOG_ENTRIES, limit)
    ]


@mcp.tool()
def search_logs(keyword: str, limit: int = 20) -> list[dict[str, Any]]:
    """Search all log fields for a case-insensitive keyword."""
    term = keyword.casefold()
    matches = [
        entry
        for entry in _LOG_ENTRIES
        if term
        in " ".join(str(value) for value in entry["record"].values()).casefold()
    ]
    return [_format_entry(entry) for entry in _recent_entries(matches, limit)]


@mcp.tool()
def filter_logs_by_level(level: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return log records matching an available severity level."""
    normalized_level = level.casefold()
    if normalized_level not in {available.casefold() for available in _AVAILABLE_LEVELS}:
        available = ", ".join(_AVAILABLE_LEVELS)
        raise ValueError(f"Unsupported log level {level!r}. Available levels: {available}.")

    matches = [
        entry for entry in _LOG_ENTRIES if _entry_level(entry).casefold() == normalized_level
    ]
    return [_format_entry(entry) for entry in _recent_entries(matches, limit)]


@mcp.tool()
def get_error_logs(limit: int = 20) -> list[dict[str, Any]]:
    """Return records marked as errors or containing a structured error detail."""
    matches = []
    for entry in _LOG_ENTRIES:
        record = entry["record"]
        if (
            _entry_level(entry).casefold() == "error"
            or record.get("error_code")
            or record.get("error_message")
        ):
            matches.append(entry)
    return [_format_entry(entry) for entry in _recent_entries(matches, limit)]


@mcp.resource("logs://available")
def available_logs() -> str:
    """Describe the local log datasets, fields, and record counts."""
    return json.dumps({"datasets": _DATASET_DETAILS}, indent=2)


if __name__ == "__main__":
    mcp.run()
