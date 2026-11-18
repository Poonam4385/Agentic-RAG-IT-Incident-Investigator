"""MCP tools for querying a Prometheus HTTP API."""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(BACKEND_ENV)

REQUEST_TIMEOUT_SECONDS = 10.0
PROMETHEUS_TOOLS = (
    "query_prometheus",
    "query_prometheus_range",
    "get_prometheus_targets",
    "get_prometheus_alerts",
    "get_prometheus_health",
)


class PrometheusAPIError(RuntimeError):
    """A safe, user-facing Prometheus API error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_headers = response_headers or {}


def _configuration() -> tuple[str | None, str | None, str | None, str | None, str | None]:
    base_url = os.getenv("PROMETHEUS_URL", "").strip()
    bearer_token = os.getenv("PROMETHEUS_BEARER_TOKEN", "").strip() or None
    username = os.getenv("PROMETHEUS_USERNAME", "").strip() or None
    password = os.getenv("PROMETHEUS_BEARER_PASSWORD", "").strip() or None
    if not base_url:
        return None, bearer_token, username, password, "PROMETHEUS_URL is not configured."

    parsed_url = urlsplit(base_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        return (
            None,
            bearer_token,
            username,
            password,
            "PROMETHEUS_URL must be a valid HTTP(S) URL without credentials.",
        )
    if not bearer_token and bool(username) != bool(password):
        return (
            None,
            bearer_token,
            username,
            password,
            "Configure both PROMETHEUS_USERNAME and PROMETHEUS_BEARER_PASSWORD for Basic authentication.",
        )
    return base_url.rstrip("/"), bearer_token, username, password, None


def _safe_message(message: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        message = message.replace(secret, "[REDACTED]")
    return message


def _authentication_mode(
    bearer_token: str | None, username: str | None, password: str | None
) -> str:
    if bearer_token:
        return "bearer"
    if username and password:
        return "basic"
    return "none"


def _safe_response_headers(response: httpx.Response) -> dict[str, str]:
    headers = {
        key: response.headers[key][:120]
        for key in ("server", "content-type")
        if response.headers.get(key)
    }
    challenge = response.headers.get("www-authenticate", "")
    schemes = re.findall(r"(?:^|,)\s*([A-Za-z][A-Za-z0-9_-]*)\s+", challenge)
    if schemes:
        headers["www-authenticate"] = ", ".join(sorted(set(schemes)))
    return headers


def _api_request_detailed(
    endpoint: str, params: dict[str, str] | None = None
) -> tuple[dict[str, Any], int]:
    base_url, bearer_token, username, password, configuration_error = _configuration()
    if configuration_error:
        raise PrometheusAPIError(configuration_error)

    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    auth = (
        httpx.BasicAuth(username, password)
        if not bearer_token and username and password
        else None
    )
    try:
        response = httpx.get(
            f"{base_url}/api/v1/{endpoint}",
            params=params,
            headers=headers,
            auth=auth,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise PrometheusAPIError("Prometheus request timed out.") from exc
    except httpx.RequestError as exc:
        raise PrometheusAPIError("Could not connect to the Prometheus API.") from exc

    response_headers = _safe_response_headers(response)
    if response.status_code == 401:
        raise PrometheusAPIError(
            "Prometheus authentication failed.",
            status_code=response.status_code,
            response_headers=response_headers,
        )
    if response.status_code == 403:
        raise PrometheusAPIError(
            "Prometheus denied access; the configured identity may lack permission.",
            status_code=response.status_code,
            response_headers=response_headers,
        )
    if response.status_code < 200 or response.status_code >= 300:
        raise PrometheusAPIError(
            f"Prometheus returned HTTP {response.status_code}.",
            status_code=response.status_code,
            response_headers=response_headers,
        )

    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise PrometheusAPIError(
            "Prometheus returned an invalid JSON response.",
            status_code=response.status_code,
            response_headers=response_headers,
        ) from exc
    if not isinstance(payload, dict):
        raise PrometheusAPIError(
            "Prometheus returned an invalid API response.",
            status_code=response.status_code,
            response_headers=response_headers,
        )
    if payload.get("status") != "success":
        error = payload.get("error")
        message = str(error) if error else "Prometheus reported an API error."
        secrets = tuple(value for value in (bearer_token, username, password) if value)
        raise PrometheusAPIError(
            _safe_message(message, secrets),
            status_code=response.status_code,
            response_headers=response_headers,
        )
    data = payload.get("data")
    if not isinstance(data, dict):
        raise PrometheusAPIError(
            "Prometheus returned an invalid data payload.",
            status_code=response.status_code,
            response_headers=response_headers,
        )
    return data, response.status_code


def _api_request(endpoint: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    data, _ = _api_request_detailed(endpoint, params)
    return data


def _validate_query(query: str) -> None:
    if not query.strip():
        raise ValueError("query must not be empty.")


def _timestamp_seconds(value: str, parameter: str) -> float:
    try:
        return float(value)
    except ValueError:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError as exc:
            raise ValueError(
                f"{parameter} must be a Unix timestamp or RFC3339 timestamp."
            ) from exc


_STEP_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m|h|d|w|y)$")
_STEP_SECONDS = {
    "ms": 0.001,
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
    "y": 31536000,
}


def _validate_step(step: str) -> None:
    match = _STEP_PATTERN.fullmatch(step.strip())
    if not match or float(match.group(1)) * _STEP_SECONDS[match.group(2)] <= 0:
        raise ValueError("step must be a positive Prometheus duration, such as '30s' or '5m'.")


mcp = FastMCP("prometheus-mcp-server")


@mcp.tool()
def query_prometheus(query: str, time: str | None = None) -> dict[str, Any]:
    """Execute an instant PromQL query."""
    _validate_query(query)
    params = {"query": query}
    if time is not None:
        _timestamp_seconds(time, "time")
        params["time"] = time
    data = _api_request("query", params)
    result = data.get("result")
    if not isinstance(result, list):
        raise PrometheusAPIError("Prometheus returned an invalid instant-query result.")
    return {"resultType": data.get("resultType"), "result": result}


@mcp.tool()
def query_prometheus_range(
    query: str, start: str, end: str, step: str
) -> dict[str, Any]:
    """Execute a range PromQL query over a validated time range."""
    _validate_query(query)
    start_seconds = _timestamp_seconds(start, "start")
    end_seconds = _timestamp_seconds(end, "end")
    if start_seconds >= end_seconds:
        raise ValueError("start must be earlier than end.")
    _validate_step(step)

    data = _api_request(
        "query_range",
        {"query": query, "start": start, "end": end, "step": step},
    )
    result = data.get("result")
    if not isinstance(result, list):
        raise PrometheusAPIError("Prometheus returned an invalid range-query result.")
    return {"resultType": data.get("resultType"), "result": result}


@mcp.tool()
def get_prometheus_targets() -> list[dict[str, Any]]:
    """Return useful status information for active Prometheus scrape targets."""
    data = _api_request("targets")
    targets = data.get("activeTargets")
    if not isinstance(targets, list):
        raise PrometheusAPIError("Prometheus returned an invalid targets response.")
    return [
        {
            "health": target.get("health"),
            "scrapeUrl": target.get("scrapeUrl"),
            "lastScrape": target.get("lastScrape"),
            "lastScrapeDuration": target.get("lastScrapeDuration"),
            "scrapeError": target.get("lastError"),
            "labels": target.get("labels", {}),
        }
        for target in targets
        if isinstance(target, dict)
    ]


@mcp.tool()
def get_prometheus_alerts() -> list[dict[str, Any]]:
    """Return active Prometheus alerts."""
    data = _api_request("alerts")
    alerts = data.get("alerts")
    if not isinstance(alerts, list):
        raise PrometheusAPIError("Prometheus returned an invalid alerts response.")
    return [
        {
            "alertName": alert.get("labels", {}).get("alertname"),
            "state": alert.get("state"),
            "labels": alert.get("labels", {}),
            "annotations": alert.get("annotations", {}),
            "activeAt": alert.get("activeAt"),
        }
        for alert in alerts
        if isinstance(alert, dict)
    ]


@mcp.tool()
def get_prometheus_health() -> dict[str, Any]:
    """Check Prometheus API reachability and return its version when available."""
    try:
        data = _api_request("status/buildinfo")
    except PrometheusAPIError as exc:
        return {
            "connection_status": "unavailable",
            "version": None,
            "error": str(exc),
            "http_status": exc.status_code,
        }
    return {
        "connection_status": "connected",
        "version": data.get("version"),
        "error": None,
        "http_status": 200,
    }


@mcp.resource("prometheus://available")
def available_prometheus() -> str:
    """Describe Prometheus configuration status and supported API operations."""
    base_url, bearer_token, username, password, configuration_error = _configuration()
    details = {
        "connection_configured": base_url is not None,
        "authentication_configured": bool(
            _authentication_mode(bearer_token, username, password) != "none"
        ),
        "authentication_mode": _authentication_mode(
            bearer_token, username, password
        ),
        "configuration_error": configuration_error,
        "tools": list(PROMETHEUS_TOOLS),
        "api_operations": {
            "query_prometheus": "/api/v1/query",
            "query_prometheus_range": "/api/v1/query_range",
            "get_prometheus_targets": "/api/v1/targets",
            "get_prometheus_alerts": "/api/v1/alerts",
            "get_prometheus_health": "/api/v1/status/buildinfo",
        },
    }
    return json.dumps(details, indent=2)


if __name__ == "__main__":
    mcp.run()
