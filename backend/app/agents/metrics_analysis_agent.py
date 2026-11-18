"""Service metrics investigation specialist."""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.agents._specialist_utils import (
    clean_external_data,
    execution_metadata,
    gap,
    invoke_mcp_tool,
    observation,
    records_from_payload,
    stable_id,
)
from app.mcp_client.langchain_adapter import LangChainMCPAdapter
from app.schemas import Evidence


_METRIC_FIELDS = (
    "cpu_usage_percent",
    "memory_usage_percent",
    "avg_latency_ms",
    "request_count",
    "error_count",
    "db_connections",
)


class MetricsAnalysisAgent:
    """Fetch supported metrics through the existing metrics MCP session."""

    name = "metrics_analysis"
    server_name = "metrics"

    def __init__(self, adapter: LangChainMCPAdapter | None) -> None:
        self.adapter = adapter

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        if self.adapter is None:
            return self._failure(
                started_at, "No shared MCP adapter was provided for metrics analysis."
            )

        service = state.get("affected_service")
        service = service.strip() if isinstance(service, str) and service.strip() else None
        candidates: list[tuple[str, dict[str, Any]]] = [
            ("get_latest_metrics", {"limit": 20}),
        ]
        if service:
            candidates.append(
                ("get_metrics_by_service", {"service_name": service, "limit": 50})
            )
        for tool_name in (
            "get_cpu_usage",
            "get_memory_usage",
            "get_latency_metrics",
            "get_error_metrics",
            "get_database_connections",
        ):
            arguments: dict[str, Any] = {"limit": 20}
            if service:
                arguments["service_name"] = service
            candidates.append((tool_name, arguments))

        grouped: dict[str, dict[str, Any]] = {}
        tool_sources: dict[str, set[str]] = {}
        errors: list[str] = []
        successful_calls = 0
        for tool_name, arguments in candidates:
            try:
                payload = await invoke_mcp_tool(
                    self.adapter, self.server_name, tool_name, arguments
                )
                successful_calls += 1
            except Exception as exc:
                errors.append(f"{tool_name} failed: {exc}")
                continue
            for record in records_from_payload(payload):
                row = clean_external_data(record)
                if not isinstance(row, Mapping):
                    row = {"value": row}
                key_value = {
                    "service_name": row.get("service_name") or service,
                    "timestamp": row.get("timestamp"),
                }
                key = stable_id("metric-sample", key_value)
                if key not in grouped:
                    grouped[key] = dict(row)
                    tool_sources[key] = set()
                else:
                    grouped[key].update(row)
                tool_sources[key].add(tool_name)

        evidence_items: list[Evidence] = []
        for key, row in grouped.items():
            metric_values = {
                field: row[field] for field in _METRIC_FIELDS if field in row
            }
            if not metric_values and not row:
                continue
            service_name = row.get("service_name") or service
            timestamp = row.get("timestamp")
            description = (
                "Metric sample: "
                + json.dumps(metric_values or row, sort_keys=True, default=str)
            )
            evidence_items.append(
                Evidence(
                    evidence_id=key,
                    source_type="service_metrics",
                    source_name="Metrics MCP",
                    description=description,
                    observed_at=self._parse_timestamp(timestamp),
                    service=service_name if isinstance(service_name, str) else None,
                    raw_reference=clean_external_data(row),
                    metadata={
                        "retrieval_tools": sorted(tool_sources[key]),
                        "requested_time_range": {
                            "start": self._time_text(state.get("start_time")),
                            "end": self._time_text(state.get("end_time")),
                        },
                        "time_range_filter_supported": False,
                    },
                )
            )

        warnings: list[str] = []
        gaps = []
        if not evidence_items:
            gaps.append(
                gap(
                    self.name,
                    "no-metric-records",
                    "No service metric records were returned by the available metric tools.",
                    "service_metrics",
                )
            )
            warnings.append("Metrics analysis returned no metric records.")

        available_fields = {
            field for row in grouped.values() for field in _METRIC_FIELDS if field in row
        }
        for field in _METRIC_FIELDS:
            if field not in available_fields:
                gaps.append(
                    gap(
                        self.name,
                        f"missing-{field}",
                        f"No returned metric record contained '{field}'.",
                        "service_metrics",
                    )
                )
        if state.get("start_time") is not None or state.get("end_time") is not None:
            warnings.append(
                "Metrics MCP tools do not filter samples by incident time range; "
                "use returned sample timestamps when comparing to the incident."
            )

        description = f"Collected {len(evidence_items)} unique timestamped metric sample(s)."
        obs = observation(
            self.name,
            description,
            evidence_items,
            source_type="service_metrics",
            classification="current",
        )
        status = (
            "completed"
            if evidence_items
            else "no_evidence"
            if successful_calls
            else "failed"
        )
        result: dict[str, Any] = {
            "metrics_evidence": evidence_items,
            "observations": [obs],
            "evidence_gaps": gaps,
            "warnings": warnings,
            "execution_metadata": {
                self.name: execution_metadata(
                    status=status,
                    started_at=started_at,
                    evidence_count=len(evidence_items),
                    error="; ".join(errors) if errors else None,
                )
            },
        }
        if errors:
            result["errors"] = errors
        return result

    def _failure(self, started_at: datetime, message: str) -> dict[str, Any]:
        return {
            "evidence_gaps": [
                gap(
                    self.name,
                    "adapter-unavailable",
                    "Metrics analysis could not access the shared MCP client.",
                    "service_metrics",
                )
            ],
            "errors": [message],
            "execution_metadata": {
                self.name: execution_metadata(
                    status="failed",
                    started_at=started_at,
                    evidence_count=0,
                    error=message,
                )
            },
        }

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    @staticmethod
    def _time_text(value: Any) -> str | None:
        return value.isoformat() if isinstance(value, datetime) else None
