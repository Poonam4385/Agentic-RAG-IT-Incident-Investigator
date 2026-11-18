"""Grafana dashboards and alerting investigation specialist."""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.agents._specialist_utils import (
    clean_external_data,
    evidence,
    execution_metadata,
    gap,
    invoke_mcp_tool,
    observation,
    records_from_payload,
)
from app.mcp_client.langchain_adapter import LangChainMCPAdapter
from app.schemas import Evidence


class GrafanaAnalysisAgent:
    """Search relevant dashboards and retrieve alert evidence read-only."""

    name = "grafana_analysis"
    server_name = "grafana"

    def __init__(self, adapter: LangChainMCPAdapter | None) -> None:
        self.adapter = adapter

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        if self.adapter is None:
            return self._failure(
                started_at, "No shared MCP adapter was provided for Grafana analysis."
            )

        query = self._query(state)
        evidence_by_id: dict[str, Evidence] = {}
        errors: list[str] = []
        gaps = []
        successful_calls = 0
        dashboard_results: list[Any] = []

        calls: list[tuple[str, dict[str, Any]]] = [
            ("search_dashboards", {"query": query}),
            ("list_alert_rules", {}),
            ("get_alert_instances", {}),
        ]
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
                        f"Grafana evidence from '{tool_name}' could not be retrieved.",
                        "grafana",
                    )
                )
                continue
            records = records_from_payload(payload)
            if not records:
                gaps.append(
                    gap(
                        self.name,
                        f"{tool_name}-empty",
                        f"Grafana tool '{tool_name}' returned no records.",
                        "grafana",
                    )
                )
            if tool_name == "search_dashboards":
                dashboard_results = records
            for record in records:
                item = self._to_evidence(record, tool_name, state)
                evidence_by_id[item.evidence_id] = item

        dashboard_uids = []
        for dashboard in dashboard_results:
            if isinstance(dashboard, Mapping):
                uid = dashboard.get("uid")
                if isinstance(uid, str) and uid and uid not in dashboard_uids:
                    dashboard_uids.append(uid)
        for uid in dashboard_uids[:3]:
            try:
                dashboard = await invoke_mcp_tool(
                    self.adapter, self.server_name, "get_dashboard", {"uid": uid}
                )
                successful_calls += 1
            except Exception as exc:
                errors.append(f"get_dashboard failed for a discovered dashboard: {exc}")
                gaps.append(
                    gap(
                        self.name,
                        f"dashboard-detail-{uid}",
                        "A discovered dashboard's detailed configuration could not be retrieved.",
                        "grafana",
                    )
                )
                continue
            item = self._to_evidence(dashboard, "get_dashboard", state)
            evidence_by_id[item.evidence_id] = item

        items = list(evidence_by_id.values())
        status = "completed" if items else "no_evidence" if successful_calls else "failed"
        description = (
            f"Collected {len(items)} Grafana dashboard/alert evidence item(s)."
        )
        if not items and successful_calls:
            description = "Grafana tools were reachable but returned no evidence."
        obs = observation(
            self.name,
            description,
            items,
            source_type="grafana",
            classification="current",
        )
        result: dict[str, Any] = {
            "grafana_evidence": items,
            "observations": [obs],
            "evidence_gaps": gaps,
            "warnings": (
                ["Grafana analysis returned no dashboard or alert evidence."]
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
                    "Grafana analysis could not access the shared MCP client.",
                    "grafana",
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
    def _query(state: Mapping[str, Any]) -> str:
        service = state.get("affected_service")
        if isinstance(service, str) and service.strip():
            return service.strip()
        description = str(state.get("incident_description", "")).strip()
        return description or "incident"

    @staticmethod
    def _to_evidence(
        record: Any, source_tool: str, state: Mapping[str, Any]
    ) -> Evidence:
        clean_record = clean_external_data(record)
        row = clean_record if isinstance(clean_record, Mapping) else {"value": clean_record}
        title = row.get("title") or row.get("alert_name") or row.get("name")
        label_data = row.get("labels")
        labels = label_data if isinstance(label_data, Mapping) else {}
        service = (
            labels.get("service")
            or labels.get("service_name")
            or row.get("service")
            or state.get("affected_service")
        )
        severity = labels.get("severity") or row.get("severity")
        observed_at = (
            row.get("active_time")
            or row.get("activeAt")
            or row.get("startsAt")
            or row.get("time")
        )
        title_text = f" ({title})" if isinstance(title, str) and title else ""
        return evidence(
            source_type="grafana",
            source_name=f"Grafana MCP: {source_tool}",
            description=(
                f"Grafana {source_tool}{title_text}: "
                f"{json.dumps(clean_record, sort_keys=True, default=str)}"
            ),
            reference={"tool": source_tool, "result": clean_record},
            service=service if isinstance(service, str) else None,
            severity=severity if isinstance(severity, str) else None,
            observed_at=observed_at,
            metadata={"retrieval_tool": source_tool},
        )
