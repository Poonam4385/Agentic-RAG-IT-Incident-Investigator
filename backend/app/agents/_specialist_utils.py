"""Shared helpers for independent investigation specialists."""

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.mcp_client.langchain_adapter import LangChainMCPAdapter
from app.schemas import AgentObservation, Evidence, EvidenceGap
from app.schemas.evidence import EvidenceClassification, EvidenceSourceType


_EVALUATION_ONLY_KEYS = {"scenario_label", "is_anomaly"}


def stable_id(prefix: str, value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}:{digest}"


def clean_external_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: clean_external_data(item)
            for key, item in value.items()
            if key not in _EVALUATION_ONLY_KEYS
        }
    if isinstance(value, list):
        return [clean_external_data(item) for item in value]
    return value


def parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def evidence(
    *,
    source_type: EvidenceSourceType,
    source_name: str,
    description: str,
    reference: Any,
    service: str | None = None,
    severity: str | None = None,
    observed_at: Any = None,
    metadata: Mapping[str, Any] | None = None,
) -> Evidence:
    clean_reference = clean_external_data(reference)
    if isinstance(clean_reference, Mapping):
        clean_reference = dict(clean_reference)
    elif not isinstance(clean_reference, str):
        clean_reference = {"value": clean_reference}
    return Evidence(
        evidence_id=stable_id(source_type, clean_reference),
        source_type=source_type,
        source_name=source_name,
        description=description,
        observed_at=parse_datetime(observed_at),
        service=service,
        severity=severity,
        raw_reference=clean_reference,
        metadata=clean_external_data(dict(metadata or {})),
    )


def observation(
    agent_name: str,
    description: str,
    evidence_items: list[Evidence],
    *,
    source_type: str,
    classification: EvidenceClassification,
) -> AgentObservation:
    evidence_ids = sorted({item.evidence_id for item in evidence_items})
    return AgentObservation(
        observation_id=f"{agent_name}:summary",
        agent_name=agent_name,
        description=description,
        evidence_ids=evidence_ids,
        source_type=source_type,
        evidence_classification=classification,
    )


def gap(
    agent_name: str,
    key: str,
    description: str,
    source_type: EvidenceSourceType,
) -> EvidenceGap:
    return EvidenceGap(
        gap_id=f"{agent_name}:{key}",
        description=description,
        missing_sources=[source_type],
    )


async def invoke_mcp_tool(
    adapter: LangChainMCPAdapter,
    server_name: str,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> Any:
    """Invoke an already-discovered tool through the shared MCP client."""
    qualified_name = f"{server_name}__{tool_name}"
    status = adapter.client.connection_status.get(server_name)
    if status is not None and not status.get("connected", False):
        raise RuntimeError(
            f"MCP server '{server_name}' is unavailable: "
            f"{status.get('error') or 'connection failed'}"
        )
    tools = await adapter.ensure_langchain_tools()
    tool = next((item for item in tools if item.name == qualified_name), None)
    if tool is None:
        raise RuntimeError(f"MCP tool '{qualified_name}' was not discovered.")

    schema = tool.args_schema
    if schema is not None and hasattr(schema, "model_fields"):
        accepted = set(schema.model_fields)
        arguments = {key: value for key, value in arguments.items() if key in accepted}
    result = await tool.ainvoke(dict(arguments))
    return unwrap_tool_result(result)


def unwrap_tool_result(result: Any) -> Any:
    """Unwrap the common MCP client envelope without fabricating a result."""
    if not isinstance(result, Mapping):
        return result
    if result.get("is_error"):
        raise RuntimeError("MCP tool returned an error.")
    structured = result.get("structured_content")
    if isinstance(structured, Mapping) and "result" in structured:
        return structured["result"]
    if structured is not None:
        return structured
    content = result.get("content")
    if isinstance(content, list):
        decoded: list[Any] = []
        for item in content:
            text = item.get("text") if isinstance(item, Mapping) else None
            if not isinstance(text, str):
                decoded.append(item)
                continue
            try:
                decoded.append(json.loads(text))
            except json.JSONDecodeError:
                decoded.append(text)
        if len(decoded) == 1:
            return decoded[0]
        return decoded
    return result


def records_from_payload(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("records", "results", "data", "items", "alerts", "series"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return [payload]


def execution_metadata(
    *,
    status: str,
    started_at: datetime,
    evidence_count: int,
    error: str | None = None,
) -> dict[str, Any]:
    completed_at = datetime.now(timezone.utc)
    result: dict[str, Any] = {
        "status": status,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "duration_seconds": max(
            0.0, (completed_at - started_at).total_seconds()
        ),
        "evidence_count": evidence_count,
    }
    if error:
        result["error"] = error
    return result
