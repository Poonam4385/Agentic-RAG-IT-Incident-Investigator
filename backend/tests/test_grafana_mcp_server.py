import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from app.mcp_servers import grafana_mcp_server as server


def configure(monkeypatch, url="https://grafana.example", token="test-token"):
    monkeypatch.setenv("GRAFANA_URL", url)
    monkeypatch.setenv("GRAFANA_SERVICE_ACCOUNT_TOKEN", token)


def response(payload, status_code=200):
    result = Mock()
    result.status_code = status_code
    result.json.return_value = payload
    return result


def test_list_dashboards(monkeypatch):
    configure(monkeypatch)
    request = Mock(return_value=response([{
        "uid": "abc",
        "title": "Payments",
        "url": "/d/abc/payments",
        "folderTitle": "Services",
        "type": "dash-db",
    }]))
    monkeypatch.setattr(server.httpx, "get", request)

    dashboards = server.list_dashboards()

    assert dashboards == [{
        "uid": "abc",
        "title": "Payments",
        "url": "/d/abc/payments",
        "folderTitle": "Services",
        "type": "dash-db",
    }]
    assert request.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test-token"
    }


def test_search_dashboards(monkeypatch):
    configure(monkeypatch)
    request = Mock(return_value=response([{"uid": "abc", "title": "Payments"}]))
    monkeypatch.setattr(server.httpx, "get", request)

    assert server.search_dashboards("payment")[0]["title"] == "Payments"
    assert request.call_args.kwargs["params"]["query"] == "payment"


def test_get_dashboard_complete_configuration(monkeypatch):
    configure(monkeypatch)
    payload = {
        "dashboard": {
            "uid": "abc",
            "title": "Payments",
            "description": "Payment services",
            "panels": [{"id": 1, "datasource": {"uid": "prom-main"}}],
        },
        "meta": {"folderTitle": "Services"},
    }
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=response(payload)))

    result = server.get_dashboard("abc")

    assert result["uid"] == "abc"
    assert result["description"] == "Payment services"
    assert result["datasource_references"] == [{"uid": "prom-main"}]
    assert result["metadata"] == {"folderTitle": "Services"}


def test_list_alert_rules(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=response([{
        "uid": "rule-1",
        "title": "High latency",
        "condition": "A",
        "labels": {"severity": "warning"},
        "annotations": {"summary": "Latency is high"},
        "folderUID": "folder-1",
        "folderTitle": "Services",
        "interval": "1m",
    }])))

    rule = server.list_alert_rules()[0]

    assert rule["uid"] == "rule-1"
    assert rule["condition"] == "A"
    assert rule["folder"]["title"] == "Services"
    assert rule["evaluation_interval"] == "1m"


def test_get_alert_instances(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=response([{
        "labels": {"alertname": "HighLatency"},
        "annotations": {"summary": "Latency high"},
        "status": {"state": "firing"},
        "startsAt": "2026-11-05T10:00:00Z",
        "fingerprint": "fingerprint-1",
    }])))

    alert = server.get_alert_instances()[0]

    assert alert["alert_name"] == "HighLatency"
    assert alert["status"] == "firing"
    assert alert["fingerprint"] == "fingerprint-1"


def test_grafana_health(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=response({
        "database": "ok",
        "version": "11.2.0",
        "commit": "abc123",
    })))

    assert server.get_grafana_health() == {
        "connection_status": "connected",
        "database": "ok",
        "version": "11.2.0",
        "commit": "abc123",
        "http_status": 200,
        "error": None,
    }


def test_missing_configuration(monkeypatch):
    configure(monkeypatch, url="", token="")

    with pytest.raises(server.GrafanaAPIError, match="GRAFANA_URL is not configured"):
        server.list_dashboards()
    assert server.get_grafana_health()["connection_status"] == "unavailable"


@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (401, "authentication failed"),
        (403, "denied access"),
        (404, "not found"),
        (429, "rate limit"),
    ],
)
def test_http_errors(monkeypatch, status_code, message):
    configure(monkeypatch)
    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=response({}, status_code))
    )

    with pytest.raises(server.GrafanaAPIError, match=message):
        server.list_dashboards()


def test_dashboard_not_found(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=response({}, status_code=404))
    )

    with pytest.raises(server.GrafanaAPIError, match="not found") as error:
        server.get_dashboard("missing")
    assert error.value.status_code == 404


def test_connection_timeout(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(
        server.httpx, "get", Mock(side_effect=httpx.TimeoutException("timeout"))
    )

    with pytest.raises(server.GrafanaAPIError, match="timed out"):
        server.list_dashboards()


def test_malformed_api_response(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=response({"wrong": []})))

    with pytest.raises(server.GrafanaAPIError, match="invalid dashboard-search"):
        server.list_dashboards()


def test_token_is_not_exposed_in_errors_or_resource(monkeypatch):
    token = "private-grafana-token"
    configure(monkeypatch, token=token)
    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=response({}, status_code=401))
    )

    with pytest.raises(server.GrafanaAPIError) as error:
        server.list_dashboards()
    resource = server.available_grafana()
    assert token not in str(error.value)
    assert token not in resource


def test_token_echoed_in_api_response_is_redacted(monkeypatch):
    token = "response-echoed-token"
    configure(monkeypatch, token=token)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=response([{"title": f"Dashboard {token}"}])),
    )

    dashboards = server.list_dashboards()

    assert token not in json.dumps(dashboards)
    assert dashboards[0]["title"] == "Dashboard [REDACTED]"


def test_tool_and_resource_registration(monkeypatch):
    configure(monkeypatch)
    tools, resources = asyncio.run(_registered_capabilities())

    assert {tool.name for tool in tools} == set(server.GRAFANA_TOOLS)
    assert [str(resource.uri) for resource in resources] == ["grafana://available"]
    resource_data = json.loads(server.available_grafana())
    assert resource_data["authentication_configured"] is True
    assert token_not_in(resource_data)


async def _registered_capabilities():
    return await server.mcp.list_tools(), await server.mcp.list_resources()


def token_not_in(resource_data):
    return "test-token" not in json.dumps(resource_data)
