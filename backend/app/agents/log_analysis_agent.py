"""Read-only application log investigation specialist."""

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


class LogAnalysisAgent:
    """Search logs and return attributed current operational evidence."""

    name = "log_analysis"
    server_name = "log"

    def __init__(self, adapter: LangChainMCPAdapter | None) -> None:
        self.adapter = adapter

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        if self.adapter is None:
            return self._failure(
                started_at, "No shared MCP adapter was provided for log analysis."
            )

        calls = [
            ("search_logs", {"keyword": self._search_term(state), "limit": 50}),
            ("get_error_logs", {"limit": 50}),
            ("filter_logs_by_level", {"level": "WARN", "limit": 50}),
        ]
        evidence_by_id: dict[str, Evidence] = {}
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
                        f"Log evidence from '{tool_name}' could not be retrieved.",
                        "application_logs",
                    )
                )
                continue

            records = records_from_payload(payload)
            if not records:
                gaps.append(
                    gap(
                        self.name,
                        f"{tool_name}-empty",
                        f"Log tool '{tool_name}' returned no matching records.",
                        "application_logs",
                    )
                )
            for record in records:
                clean_record = clean_external_data(record)
                item = self._evidence_from_record(clean_record, tool_name, state)
                existing = evidence_by_id.get(item.evidence_id)
                if existing is None:
                    evidence_by_id[item.evidence_id] = item
                else:
                    retrieval_tools = set(
                        existing.metadata.get("retrieval_tools", [])
                    )
                    retrieval_tools.add(tool_name)
                    existing.metadata["retrieval_tools"] = sorted(retrieval_tools)

        evidence_items = list(evidence_by_id.values())
        if not successful_calls:
            status = "failed"
        elif evidence_items:
            status = "completed"
        else:
            status = "no_evidence"

        description = (
            f"Retrieved {len(evidence_items)} unique log record(s) from "
            f"{successful_calls} successful log query/queries."
        )
        if not evidence_items and not errors:
            description = "Log queries completed but returned no records."
        obs = observation(
            self.name,
            description,
            evidence_items,
            source_type="application_logs",
            classification="current",
        )
        result: dict[str, Any] = {
            "log_evidence": evidence_items,
            "observations": [obs],
            "evidence_gaps": gaps,
            "warnings": (
                ["Log analysis returned no matching records."]
                if not evidence_items and successful_calls
                else []
            ),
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
                    "Log analysis could not access the shared MCP client.",
                    "application_logs",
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
    def _search_term(state: Mapping[str, Any]) -> str:
        service = state.get("affected_service")
        if isinstance(service, str) and service.strip():
            return service.strip()
        return str(state.get("incident_description", "")).strip()

    @staticmethod
    def _evidence_from_record(
        record: Any, source_tool: str, state: Mapping[str, Any]
    ) -> Evidence:
        row = record if isinstance(record, Mapping) else {"value": record}
        service = row.get("service_name") or row.get("service")
        if not isinstance(service, str):
            service = state.get("affected_service")
        observed_at = next(
            (
                row[key]
                for key in ("timestamp", "time", "observed_at", "@timestamp")
                if row.get(key) is not None
            ),
            None,
        )
        severity = row.get("level") or row.get("Level") or row.get("severity")
        serialized = json.dumps(record, sort_keys=True, default=str)
        return evidence(
            source_type="application_logs",
            source_name="Log MCP",
            description=f"Log record: {serialized}",
            reference=dict(row),
            service=service if isinstance(service, str) else None,
            severity=severity if isinstance(severity, str) else None,
            observed_at=observed_at,
            metadata={"retrieval_tools": [source_tool], "record_fields": list(row)},
        )