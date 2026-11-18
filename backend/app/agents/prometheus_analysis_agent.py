"""Prometheus investigation specialist."""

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


class PrometheusAnalysisAgent:
    """Query generic service health and available alert/target state."""

    name = "prometheus_analysis"
    server_name = "prometheus"

    def __init__(self, adapter: LangChainMCPAdapter | None) -> None:
        self.adapter = adapter

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        if self.adapter is None:
            return self._failure(
                started_at, "No shared MCP adapter was provided for Prometheus analysis."
            )

        calls: list[tuple[str, dict[str, Any]]] = [
            ("query_prometheus", {"query": "up"}),
            ("get_prometheus_alerts", {}),
            ("get_prometheus_targets", {}),
        ]
        start = state.get("start_time")
        end = state.get("end_time")
        if isinstance(start, datetime) and isinstance(end, datetime) and start < end:
            calls.insert(
                1,
                (
                    "query_prometheus_range",
                    {
                        "query": "up",
                        "start": start.isoformat(),
                        "end": end.isoformat(),
                        "step": "1m",
                    },
                ),
            )

        evidence_items: dict[str, Evidence] = {}
        errors: list[str] = []
        gaps = []
        successful_calls = 0
        for tool_name, arguments in calls:
            try:
                payload = await invoke_mcp_tool(
                    self.adapter, self.server_name, tool_name, arguments
                )
                successful_calls += 1
            except Exception as exc:
                errors.append(f"{tool_name} failed: {exc}")
                gaps.append(
                    gap(
                        self.name,
                        f"{tool_name}-failed",
                        f"Prometheus evidence from '{tool_name}' could not be retrieved.",
                        "prometheus",
                    )
                )
                continue

            records = self._prometheus_records(tool_name, payload)
            if not records:
                gaps.append(
                    gap(
                        self.name,
                        f"{tool_name}-empty",
                        f"Prometheus tool '{tool_name}' returned no records.",
                        "prometheus",
                    )
                )
            for record in records:
                item = self._to_evidence(tool_name, record, state)
                evidence_items[item.evidence_id] = item

        items = list(evidence_items.values())
        status = "completed" if items else "no_evidence" if successful_calls else "failed"
        description = (
            f"Collected {len(items)} Prometheus evidence item(s) from "
            f"{successful_calls} successful query/queries."
        )
        if not items and successful_calls:
            description = "Prometheus tools were reachable but returned no evidence."
        obs = observation(
            self.name,
            description,
            items,
            source_type="prometheus",
            classification="current",
        )
        result: dict[str, Any] = {
            "prometheus_evidence": items,
            "observations": [obs],
            "evidence_gaps": gaps,
            "warnings": (
                ["Prometheus analysis returned no evidence."]
                if not items and successful_calls
                else []
            ),
            "execution_metadata": {
                self.name: execution_metadata(
                    status=status,
                    started_at=started_at,
                    evidence_count=len(items),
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
                    "Prometheus analysis could not access the shared MCP client.",
                    "prometheus",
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
    def _prometheus_records(tool_name: str, payload: Any) -> list[Any]:
        if tool_name.startswith("query_prometheus"):
            if isinstance(payload, Mapping):
                result = payload.get("result")
                return result if isinstance(result, list) else []
            return []
        return records_from_payload(payload)

    @staticmethod
    def _to_evidence(
        tool_name: str, record: Any, state: Mapping[str, Any]
    ) -> Evidence:
        clean_record = clean_external_data(record)
        row = clean_record if isinstance(clean_record, Mapping) else {"value": clean_record}
        metric = row.get("metric")
        labels = metric if isinstance(metric, Mapping) else row.get("labels")
        labels = labels if isinstance(labels, Mapping) else {}
        service = (
            labels.get("service")
            or labels.get("service_name")
            or labels.get("job")
            or state.get("affected_service")
        )
        severity = labels.get("severity")
        active_at = (
            row.get("activeAt")
            or row.get("active_time")
            or row.get("lastScrape")
            or row.get("timestamp")
        )
        if active_at is None:
            sample = row.get("value")
            samples = row.get("values")
            if isinstance(sample, list) and sample:
                active_at = sample[0]
            elif isinstance(samples, list) and samples:
                latest_sample = samples[-1]
                if isinstance(latest_sample, list) and latest_sample:
                    active_at = latest_sample[0]
        ref = {"tool": tool_name, "result": clean_record}
        return Evidence(
            evidence_id=stable_id("prometheus", ref),
            source_type="prometheus",
            source_name=f"Prometheus MCP: {tool_name}",
            description=f"Prometheus result from '{tool_name}': {row}",
            observed_at=PrometheusAnalysisAgent._parse_timestamp(active_at),
            time_range_start=state.get("start_time")
            if tool_name == "query_prometheus_range"
            else None,
            time_range_end=state.get("end_time")
            if tool_name == "query_prometheus_range"
            else None,
            service=service if isinstance(service, str) else None,
            severity=severity if isinstance(severity, str) else None,
            raw_reference=ref,
            metadata={"query": "up" if tool_name.startswith("query_prometheus") else None},
        )

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if isinstance(value, (int, float)):
            try:
                return datetime.fromtimestamp(value, tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        return None
