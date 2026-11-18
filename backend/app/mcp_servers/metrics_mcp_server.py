"""MCP tools for inspecting local service metrics."""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP


DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "metrics"
    / "processed"
    / "metrics.csv"
)
EVALUATION_FIELDS = {"scenario_label", "is_anomaly"}
OPERATIONAL_FIELDS = (
    "timestamp",
    "service_name",
    "cpu_usage_percent",
    "memory_usage_percent",
    "request_count",
    "error_count",
    "avg_latency_ms",
    "active_connections",
    "db_connections",
    "disk_usage_percent",
)


def _read_metrics() -> tuple[list[dict[str, str]], list[str]]:
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        fields = reader.fieldnames or []
        records = list(reader)
    return records, fields


_METRICS, _DATASET_FIELDS = _read_metrics()
_AVAILABLE_FIELDS = [
    field
    for field in OPERATIONAL_FIELDS
    if field in _DATASET_FIELDS and field not in EVALUATION_FIELDS
]
_SUPPORTED_METRICS = [
    field for field in _AVAILABLE_FIELDS if field not in {"timestamp", "service_name"}
]
_SORTED_METRICS = sorted(
    _METRICS,
    key=lambda record: datetime.strptime(record["timestamp"], "%Y-%m-%d %H:%M:%S"),
    reverse=True,
)


def _project_record(record: dict[str, str]) -> dict[str, str]:
    return {field: record[field] for field in _AVAILABLE_FIELDS}


def _for_service(service_name: str | None) -> list[dict[str, str]]:
    if service_name is None:
        return _SORTED_METRICS
    return [
        record
        for record in _SORTED_METRICS
        if record["service_name"].casefold() == service_name.casefold()
    ]


def _usage_records(
    metric_field: str, service_name: str | None, limit: int
) -> list[dict[str, str]]:
    fields = ("timestamp", "service_name", metric_field)
    return [
        {field: record[field] for field in fields}
        for record in _for_service(service_name)[: max(limit, 0)]
    ]


mcp = FastMCP("metrics-mcp-server")


@mcp.tool()
def get_latest_metrics(limit: int = 20) -> list[dict[str, str]]:
    """Return the latest service metric records."""
    return [_project_record(record) for record in _SORTED_METRICS[: max(limit, 0)]]


@mcp.tool()
def get_metrics_by_service(service_name: str, limit: int = 20) -> list[dict[str, str]]:
    """Return the latest metrics for one service."""
    return [
        _project_record(record)
        for record in _for_service(service_name)[: max(limit, 0)]
    ]


@mcp.tool()
def get_cpu_usage(
    service_name: str | None = None, limit: int = 20
) -> list[dict[str, str]]:
    """Return timestamped CPU usage, optionally for one service."""
    return _usage_records("cpu_usage_percent", service_name, limit)


@mcp.tool()
def get_memory_usage(
    service_name: str | None = None, limit: int = 20
) -> list[dict[str, str]]:
    """Return timestamped memory usage, optionally for one service."""
    return _usage_records("memory_usage_percent", service_name, limit)


@mcp.tool()
def get_latency_metrics(
    service_name: str | None = None, limit: int = 20
) -> list[dict[str, str]]:
    """Return timestamped average latency, optionally for one service."""
    return _usage_records("avg_latency_ms", service_name, limit)


@mcp.tool()
def get_error_metrics(
    service_name: str | None = None, limit: int = 20
) -> list[dict[str, str]]:
    """Return timestamped request and error counts, optionally for one service."""
    return [
        {
            "timestamp": record["timestamp"],
            "service_name": record["service_name"],
            "request_count": record["request_count"],
            "error_count": record["error_count"],
        }
        for record in _for_service(service_name)[: max(limit, 0)]
    ]


@mcp.tool()
def get_database_connections(
    service_name: str | None = None, limit: int = 20
) -> list[dict[str, str]]:
    """Return timestamped database connection counts, optionally for one service."""
    return _usage_records("db_connections", service_name, limit)


@mcp.tool()
def get_service_summary(service_name: str) -> dict[str, Any]:
    """Summarize supported operational metrics for one service."""
    records = _for_service(service_name)
    summary: dict[str, Any] = {"service_name": service_name, "record_count": len(records)}
    calculations = (
        ("cpu_usage_percent", "average_cpu_usage", "maximum_cpu_usage", "average_max"),
        (
            "memory_usage_percent",
            "average_memory_usage",
            "maximum_memory_usage",
            "average_max",
        ),
        ("avg_latency_ms", "average_latency_ms", "maximum_latency_ms", "average_max"),
        ("request_count", "total_requests", None, "sum"),
        ("error_count", "total_errors", None, "sum"),
        ("db_connections", "maximum_db_connections", None, "max"),
    )
    for field, first_name, second_name, calculation in calculations:
        if field not in _SUPPORTED_METRICS or not records:
            continue
        values = [float(record[field]) for record in records]
        if calculation == "average_max":
            summary[first_name] = round(sum(values) / len(values), 2)
            summary[second_name] = max(values)
        elif calculation == "sum":
            summary[first_name] = sum(values)
        else:
            summary[first_name] = max(values)
    return summary


@mcp.resource("metrics://available")
def available_metrics() -> str:
    """Describe available operational metrics without evaluation labels."""
    timestamps = [record["timestamp"] for record in _METRICS]
    details = {
        "dataset": DATA_PATH.name,
        "record_count": len(_METRICS),
        "available_services": sorted(
            {record["service_name"] for record in _METRICS}
        ),
        "fields": _AVAILABLE_FIELDS,
        "timestamp_range": {
            "start": min(timestamps) if timestamps else None,
            "end": max(timestamps) if timestamps else None,
        },
        "supported_metrics": _SUPPORTED_METRICS,
    }
    return json.dumps(details, indent=2)


if __name__ == "__main__":
    mcp.run()
