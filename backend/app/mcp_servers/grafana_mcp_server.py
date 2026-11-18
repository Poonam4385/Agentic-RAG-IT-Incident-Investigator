"""MCP tools for reading Grafana dashboards and alerting data."""

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(BACKEND_ENV)

REQUEST_TIMEOUT_SECONDS = 10.0
GRAFANA_TOOLS = (
    "list_dashboards",
    "search_dashboards",
    "get_dashboard",
    "list_alert_rules",
    "get_alert_instances",
    "get_grafana_health",
)


class GrafanaAPIError(RuntimeError):
    """A safe, user-facing Grafana API error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _configuration() -> tuple[str | None, str | None, str | None]:
    base_url = os.getenv("GRAFANA_URL", "").strip()
    token = os.getenv("GRAFANA_SERVICE_ACCOUNT_TOKEN", "").strip() or None
    if not base_url:
        return None, token, "GRAFANA_URL is not configured."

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
            token,
            "GRAFANA_URL must be a valid HTTP(S) URL without credentials.",
        )
    return base_url.rstrip("/"), token, None


def _redact_token(value: Any, token: str | None) -> Any:
    if not token:
        return value
    if isinstance(value, str):
        return value.replace(token, "[REDACTED]")
    if isinstance(value, list):
        return [_redact_token(item, token) for item in value]
    if isinstance(value, dict):
        return {
            key: _redact_token(item, token)
            for key, item in value.items()
        }
    return value


def _api_request(path: str, params: dict[str, str] | None = None) -> Any:
    base_url, token, configuration_error = _configuration()
    if configuration_error:
        raise GrafanaAPIError(configuration_error)

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.get(
            f"{base_url}{path}",
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise GrafanaAPIError("Grafana request timed out.") from exc
    except httpx.RequestError as exc:
        raise GrafanaAPIError("Could not connect to the Grafana API.") from exc

    if response.status_code == 401:
        raise GrafanaAPIError(
            "Grafana authentication failed.", status_code=response.status_code
        )
    if response.status_code == 403:
        raise GrafanaAPIError(
            "Grafana denied access; the service account may lack permission.",
            status_code=response.status_code,
        )
    if response.status_code == 404:
        raise GrafanaAPIError(
            "Grafana API endpoint or requested resource was not found.",
            status_code=response.status_code,
        )
    if response.status_code == 429:
        raise GrafanaAPIError(
            "Grafana rate limit exceeded; retry later.",
            status_code=response.status_code,
        )
    if response.status_code < 200 or response.status_code >= 300:
        raise GrafanaAPIError(
            f"Grafana returned HTTP {response.status_code}.",
            status_code=response.status_code,
        )

    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise GrafanaAPIError(
            "Grafana returned an invalid JSON response.",
            status_code=response.status_code,
        ) from exc
    return _redact_token(payload, token)


def _dashboard_metadata(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "uid": item.get("uid"),
        "title": item.get("title"),
        "url": item.get("url"),
        "folderTitle": item.get("folderTitle"),
        "type": item.get("type"),
    }


def _datasource_references(value: Any) -> list[Any]:
    references: list[Any] = []
    if isinstance(value, dict):
        datasource = value.get("datasource")
        if datasource is not None and datasource not in references:
            references.append(datasource)
        for nested in value.values():
            references.extend(_datasource_references(nested))
    elif isinstance(value, list):
        for nested in value:
            references.extend(_datasource_references(nested))
    unique: list[Any] = []
    for reference in references:
        if reference not in unique:
            unique.append(reference)
    return unique


mcp = FastMCP("grafana-mcp-server")


@mcp.tool()
def list_dashboards() -> list[dict[str, Any]]:
    """List dashboards available to the configured Grafana service account."""
    data = _api_request("/api/search", {"type": "dash-db"})
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise GrafanaAPIError("Grafana returned an invalid dashboard-search response.")
    return [_dashboard_metadata(item) for item in data]


@mcp.tool()
def search_dashboards(query: str) -> list[dict[str, Any]]:
    """Search dashboard titles and metadata by keyword."""
    if not query.strip():
        raise ValueError("query must not be empty.")
    data = _api_request("/api/search", {"type": "dash-db", "query": query})
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise GrafanaAPIError("Grafana returned an invalid dashboard-search response.")
    return [_dashboard_metadata(item) for item in data]


@mcp.tool()
def get_dashboard(uid: str) -> dict[str, Any]:
    """Retrieve a dashboard's full configuration by UID."""
    if not uid.strip():
        raise ValueError("uid must not be empty.")
    data = _api_request(f"/api/dashboards/uid/{quote(uid, safe='')}")
    if not isinstance(data, dict):
        raise GrafanaAPIError("Grafana returned an invalid dashboard response.")
    dashboard = data.get("dashboard")
    meta = data.get("meta", {})
    if not isinstance(dashboard, dict) or not isinstance(meta, dict):
        raise GrafanaAPIError("Grafana returned an invalid dashboard response.")
    panels = dashboard.get("panels", [])
    if not isinstance(panels, list):
        raise GrafanaAPIError("Grafana returned an invalid panels configuration.")
    return {
        "title": dashboard.get("title"),
        "uid": dashboard.get("uid"),
        "description": dashboard.get("description"),
        "panels": panels,
        "datasource_references": _datasource_references(dashboard),
        "metadata": meta,
        "dashboard_configuration": dashboard,
    }


@mcp.tool()
def list_alert_rules() -> list[dict[str, Any]]:
    """List Grafana-provisioned alert rules."""
    data = _api_request("/api/v1/provisioning/alert-rules")
    if not isinstance(data, list) or not all(isinstance(rule, dict) for rule in data):
        raise GrafanaAPIError("Grafana returned an invalid alert-rules response.")
    return [
        {
            "uid": rule.get("uid"),
            "title": rule.get("title"),
            "condition": rule.get("condition"),
            "labels": rule.get("labels", {}),
            "annotations": rule.get("annotations", {}),
            "folder": {
                "uid": rule.get("folderUID"),
                "title": rule.get("folderTitle"),
            },
            "evaluation_interval": rule.get("interval"),
        }
        for rule in data
    ]


@mcp.tool()
def get_alert_instances() -> list[dict[str, Any]]:
    """Retrieve current Grafana Alertmanager alert instances."""
    data = _api_request("/api/alertmanager/grafana/api/v2/alerts")
    if not isinstance(data, list) or not all(isinstance(alert, dict) for alert in data):
        raise GrafanaAPIError("Grafana returned an invalid alert-instances response.")
    return [
        {
            "alert_name": alert.get("labels", {}).get("alertname"),
            "status": alert.get("status", {}).get("state"),
            "labels": alert.get("labels", {}),
            "annotations": alert.get("annotations", {}),
            "active_time": alert.get("startsAt"),
            "fingerprint": alert.get("fingerprint"),
        }
        for alert in data
    ]


@mcp.tool()
def get_grafana_health() -> dict[str, Any]:
    """Check Grafana API connectivity and return safe health metadata."""
    try:
        data = _api_request("/api/health")
    except GrafanaAPIError as exc:
        return {
            "connection_status": "unavailable",
            "database": None,
            "version": None,
            "commit": None,
            "http_status": exc.status_code,
            "error": str(exc),
        }
    if not isinstance(data, dict):
        raise GrafanaAPIError("Grafana returned an invalid health response.")
    return {
        "connection_status": "connected",
        "database": data.get("database"),
        "version": data.get("version"),
        "commit": data.get("commit"),
        "http_status": 200,
        "error": None,
    }


@mcp.resource("grafana://available")
def available_grafana() -> str:
    """Describe Grafana configuration and supported API operations."""
    base_url, token, configuration_error = _configuration()
    return json.dumps(
        {
            "connection_configured": base_url is not None,
            "authentication_configured": token is not None,
            "tools": list(GRAFANA_TOOLS),
            "api_operations": {
                "list_dashboards": "GET /api/search?type=dash-db",
                "search_dashboards": "GET /api/search?type=dash-db&query=...",
                "get_dashboard": "GET /api/dashboards/uid/{uid}",
                "list_alert_rules": "GET /api/v1/provisioning/alert-rules",
                "get_alert_instances": (
                    "GET /api/alertmanager/grafana/api/v2/alerts"
                ),
                "get_grafana_health": "GET /api/health",
            },
            "configuration_error": configuration_error,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()
