"""Safely validate the configured Prometheus API and report live results."""

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

logging.getLogger("httpx").setLevel(logging.WARNING)

from app.mcp_servers import prometheus_mcp_server as prometheus


def _is_query_data(data: dict[str, Any]) -> bool:
    return isinstance(data.get("resultType"), str) and isinstance(
        data.get("result"), list
    ) and all(isinstance(item, dict) for item in data["result"])


def _is_range_data(data: dict[str, Any]) -> bool:
    if not _is_query_data(data) or data["resultType"] != "matrix":
        return False
    return all(
        isinstance(item.get("values"), list)
        and all(isinstance(sample, list) and len(sample) >= 2 for sample in item["values"])
        for item in data["result"]
    )


def _is_targets_data(data: dict[str, Any]) -> bool:
    return isinstance(data.get("activeTargets"), list) and all(
        isinstance(target, dict) for target in data["activeTargets"]
    )


def _is_alerts_data(data: dict[str, Any]) -> bool:
    return isinstance(data.get("alerts"), list) and all(
        isinstance(alert, dict) for alert in data["alerts"]
    )


def _is_health_data(data: dict[str, Any]) -> bool:
    return isinstance(data.get("version"), str) and bool(data["version"])


def _run_operation(
    name: str,
    endpoint: str,
    params: dict[str, str] | None,
    validator: Callable[[dict[str, Any]], bool],
    count: Callable[[dict[str, Any]], int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    print(f"\n{name}")
    try:
        data, status_code = prometheus._api_request_detailed(endpoint, params)
    except prometheus.PrometheusAPIError as exc:
        message = str(exc)
        if exc.status_code == 404 and endpoint == "targets":
            message = (
                "The configured Prometheus API does not expose the targets endpoint; "
                "this endpoint may be unavailable on the hosted metrics provider."
            )
        result = {
            "operation": name,
            "http_status": exc.status_code,
            "success": False,
            "response_structure_valid": False,
            "error": message,
            "response_headers": exc.response_headers,
        }
        print(json.dumps(result, indent=2))
        return result, None

    valid = validator(data)
    result = {
        "operation": name,
        "http_status": status_code,
        "success": valid,
        "response_structure_valid": valid,
    }
    if valid and count:
        result["result_count"] = count(data)
    print(json.dumps(result, indent=2))
    return result, data if valid else None


def _classify_provider(base_url: str | None) -> str:
    if not base_url:
        return "unknown"
    host = urlsplit(base_url).hostname or ""
    if host.endswith("grafana.net"):
        return "hosted Grafana Cloud"
    return "self-hosted or other"


def main() -> int:
    config = prometheus._configuration()
    base_url, bearer_token, username, password, config_error = config
    auth_mode = prometheus._authentication_mode(bearer_token, username, password)
    print("Prometheus live connectivity validation")
    print(f"URL configured and valid: {base_url is not None}")
    print(f"Provider type: {_classify_provider(base_url)}")
    print(f"Authentication mode: {auth_mode}")
    print(f"Bearer token configured: {bool(bearer_token)}")
    print(f"Basic authentication configured: {bool(username and password)}")
    if config_error:
        print(f"Configuration error: {config_error}")
        return 2

    end = datetime.now(timezone.utc)
    start = end - timedelta(minutes=5)
    end_text = end.isoformat().replace("+00:00", "Z")
    start_text = start.isoformat().replace("+00:00", "Z")

    operations: list[dict[str, Any]] = []
    health, health_data = _run_operation(
        "Health / build information",
        "status/buildinfo",
        None,
        _is_health_data,
    )
    operations.append(health)
    if health["http_status"] in (401, 403) or health["http_status"] is None:
        return _finish(operations, None)

    instant, instant_data = _run_operation(
        "Instant PromQL query: up",
        "query",
        {"query": "up"},
        _is_query_data,
        lambda data: len(data["result"]),
    )
    operations.append(instant)
    if instant_data is not None:
        values = [
            str(item["value"][1])
            for item in instant_data["result"]
            if isinstance(item.get("value"), list) and len(item["value"]) >= 2
        ]
        print(f"up samples: {values}")
        print(
            "Interpretation: 1 means the monitored target is up; "
            "0 means it is down."
        )
    if instant["http_status"] in (401, 403) or instant["http_status"] is None:
        return _finish(operations, health_data)

    ranged, range_data = _run_operation(
        "Range PromQL query: up (last 5 minutes, 60s step)",
        "query_range",
        {
            "query": "up",
            "start": start_text,
            "end": end_text,
            "step": "60s",
        },
        _is_range_data,
        lambda data: len(data["result"]),
    )
    operations.append(ranged)
    if range_data is not None:
        ranged["sample_count"] = sum(
            len(item["values"]) for item in range_data["result"]
        )
        print(f"Range samples: {ranged['sample_count']}")
    if ranged["http_status"] in (401, 403) or ranged["http_status"] is None:
        return _finish(operations, health_data)

    targets, target_data = _run_operation(
        "Scrape targets",
        "targets",
        None,
        _is_targets_data,
        lambda data: len(data["activeTargets"]),
    )
    operations.append(targets)
    if targets["http_status"] in (401, 403) or targets["http_status"] is None:
        return _finish(operations, health_data)

    alerts, _ = _run_operation(
        "Active alerts",
        "alerts",
        None,
        _is_alerts_data,
        lambda data: len(data["alerts"]),
    )
    operations.append(alerts)
    return _finish(operations, health_data)


def _finish(
    operations: list[dict[str, Any]], health_data: dict[str, Any] | None
) -> int:
    if health_data and health_data.get("version"):
        print(f"\nPrometheus version: {health_data['version']}")
    if len(operations) == 5 and all(item["success"] for item in operations):
        status = "LIVE CONNECTION SUCCESSFUL"
        exit_code = 0
    elif any(item["http_status"] == 401 for item in operations):
        status = "AUTHENTICATION FAILED"
        exit_code = 1
    elif any(item["http_status"] == 403 for item in operations):
        status = "PARTIALLY VERIFIED"
        exit_code = 1
    elif any(item["success"] for item in operations):
        status = "PARTIALLY VERIFIED"
        exit_code = 1
    else:
        status = "CONNECTION FAILED"
        exit_code = 1
    print(f"\nFinal status: {status}")
    if status == "AUTHENTICATION FAILED":
        print(
            "Check the configured Prometheus username and access-policy token "
            "(or Bearer token, if that auth mode is intended) and confirm they "
            "belong to this metrics instance. Credentials were not displayed."
        )
    elif status == "PARTIALLY VERIFIED" and any(
        item["http_status"] == 403 for item in operations
    ):
        print(
            "The endpoint is reachable, but the configured identity was denied "
            "access. Check its permissions for the requested Prometheus APIs."
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
