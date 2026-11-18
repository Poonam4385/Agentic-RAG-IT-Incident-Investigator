import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from app.mcp_servers import prometheus_mcp_server as server


def set_config(monkeypatch, url="http://prometheus.example", token=""):
    monkeypatch.setenv("PROMETHEUS_URL", url)
    monkeypatch.setenv("PROMETHEUS_BEARER_TOKEN", token)
    monkeypatch.delenv("PROMETHEUS_USERNAME", raising=False)
    monkeypatch.delenv("PROMETHEUS_BEARER_PASSWORD", raising=False)


def mock_response(payload, status_code=200, headers=None):
    response = Mock()
    response.status_code = status_code
    response.json.return_value = payload
    response.headers = headers or {}
    return response


def test_successful_instant_query(monkeypatch):
    set_config(monkeypatch)
    request = Mock(return_value=mock_response({
        "status": "success",
        "data": {"resultType": "vector", "result": [{"value": [1, "7"]}]},
    }))
    monkeypatch.setattr(server.httpx, "get", request)

    result = server.query_prometheus("up")

    assert result["resultType"] == "vector"
    assert result["result"][0]["value"] == [1, "7"]
    assert request.call_args.args[0] == "http://prometheus.example/api/v1/query"


def test_successful_range_query(monkeypatch):
    set_config(monkeypatch)
    request = Mock(return_value=mock_response({
        "status": "success",
        "data": {"resultType": "matrix", "result": [{"values": [[1, "2"]]}]},
    }))
    monkeypatch.setattr(server.httpx, "get", request)

    result = server.query_prometheus_range("up", "100", "200", "30s")

    assert result["resultType"] == "matrix"
    assert request.call_args.kwargs["params"]["step"] == "30s"


def test_successful_target_retrieval(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=mock_response({
            "status": "success",
            "data": {
                "activeTargets": [{
                    "health": "up",
                    "scrapeUrl": "http://target/metrics",
                    "lastScrape": "2026-11-05T00:00:00Z",
                    "lastScrapeDuration": 0.02,
                    "lastError": "",
                    "labels": {"job": "api"},
                }]
            },
        })),
    )

    assert server.get_prometheus_targets()[0]["health"] == "up"


def test_successful_alert_retrieval(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=mock_response({
            "status": "success",
            "data": {
                "alerts": [{
                    "state": "firing",
                    "labels": {"alertname": "HighLatency"},
                    "annotations": {"summary": "Latency high"},
                    "activeAt": "2026-11-05T00:00:00Z",
                }]
            },
        })),
    )

    alert = server.get_prometheus_alerts()[0]
    assert alert["alertName"] == "HighLatency"
    assert alert["state"] == "firing"


def test_successful_health_check(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=mock_response({
            "status": "success",
            "data": {"version": "2.54.1"},
        })),
    )

    assert server.get_prometheus_health() == {
        "connection_status": "connected",
        "version": "2.54.1",
        "error": None,
        "http_status": 200,
    }


def test_missing_prometheus_url(monkeypatch):
    set_config(monkeypatch, url="")

    with pytest.raises(server.PrometheusAPIError, match="PROMETHEUS_URL is not configured"):
        server.query_prometheus("up")
    assert server.get_prometheus_health()["connection_status"] == "unavailable"


def test_authentication_failure_is_safe(monkeypatch):
    set_config(monkeypatch, token="secret-token")
    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=mock_response({}, status_code=401))
    )

    with pytest.raises(server.PrometheusAPIError, match="authentication failed") as error:
        server.query_prometheus("up")
    assert "secret-token" not in str(error.value)
    assert error.value.status_code == 401


def test_connection_timeout_is_safe(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(side_effect=httpx.TimeoutException("timeout")),
    )

    with pytest.raises(server.PrometheusAPIError, match="timed out"):
        server.query_prometheus("up")


def test_invalid_promql_api_error_is_returned_safely(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=mock_response({
            "status": "error",
            "errorType": "bad_data",
            "error": "parse error",
        })),
    )

    with pytest.raises(server.PrometheusAPIError, match="parse error"):
        server.query_prometheus("not valid")


def test_invalid_response_handling(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=mock_response({"status": "success"}))
    )

    with pytest.raises(server.PrometheusAPIError, match="invalid data payload"):
        server.query_prometheus("up")


def test_invalid_json_and_http_error_responses(monkeypatch):
    set_config(monkeypatch)
    invalid_json = mock_response({})
    invalid_json.json.side_effect = ValueError("not JSON")
    monkeypatch.setattr(server.httpx, "get", Mock(return_value=invalid_json))

    with pytest.raises(server.PrometheusAPIError, match="invalid JSON"):
        server.query_prometheus("up")

    monkeypatch.setattr(
        server.httpx, "get", Mock(return_value=mock_response({}, status_code=500))
    )
    with pytest.raises(server.PrometheusAPIError, match="HTTP 500"):
        server.query_prometheus("up")


def test_grafana_style_basic_authentication(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setenv("PROMETHEUS_USERNAME", "tenant-id")
    monkeypatch.setenv("PROMETHEUS_BEARER_PASSWORD", "access-policy-token")
    request = Mock(return_value=mock_response({
        "status": "success",
        "data": {"version": "2.54.1"},
    }))
    monkeypatch.setattr(server.httpx, "get", request)

    server._api_request("status/buildinfo")

    assert isinstance(request.call_args.kwargs["auth"], httpx.BasicAuth)
    assert request.call_args.kwargs["headers"] == {}


def test_bearer_authentication_takes_precedence_over_basic(monkeypatch):
    set_config(monkeypatch, token="configured-bearer")
    monkeypatch.setenv("PROMETHEUS_USERNAME", "tenant-id")
    monkeypatch.setenv("PROMETHEUS_BEARER_PASSWORD", "access-policy-token")
    request = Mock(return_value=mock_response({
        "status": "success",
        "data": {"version": "2.54.1"},
    }))
    monkeypatch.setattr(server.httpx, "get", request)

    server._api_request("status/buildinfo")

    assert request.call_args.kwargs["auth"] is None
    assert request.call_args.kwargs["headers"] == {
        "Authorization": "Bearer configured-bearer"
    }


def test_forbidden_response_is_distinct_from_authentication_failure(monkeypatch):
    set_config(monkeypatch)
    monkeypatch.setattr(
        server.httpx,
        "get",
        Mock(return_value=mock_response(
            {}, status_code=403, headers={"www-authenticate": 'Basic realm="metrics"'}
        )),
    )

    with pytest.raises(server.PrometheusAPIError, match="denied access") as error:
        server.query_prometheus("up")
    assert error.value.status_code == 403
    assert error.value.response_headers["www-authenticate"] == "Basic"


def test_bearer_token_is_not_exposed_in_results_or_errors(monkeypatch):
    token = "do-not-leak-token"
    set_config(monkeypatch, token=token)
    request = Mock(return_value=mock_response({
        "status": "error",
        "error": f"query failed: {token}",
    }))
    monkeypatch.setattr(server.httpx, "get", request)

    with pytest.raises(server.PrometheusAPIError) as error:
        server.query_prometheus("up")
    assert token not in str(error.value)
    assert token not in json.dumps(server.available_prometheus())
    assert request.call_args.kwargs["headers"] == {"Authorization": f"Bearer {token}"}


def test_mcp_tools_resource_and_auth_status(monkeypatch):
    set_config(monkeypatch, token="private-token")
    resource = json.loads(server.available_prometheus())
    tools, resources = asyncio.run(_registered_capabilities())

    assert resource["authentication_configured"] is True
    assert resource["authentication_mode"] == "bearer"
    assert "private-token" not in json.dumps(resource)
    assert resource["tools"] == list(server.PROMETHEUS_TOOLS)
    assert "query_prometheus_range" in resource["api_operations"]
    assert {tool.name for tool in tools} == set(server.PROMETHEUS_TOOLS)
    assert [str(resource.uri) for resource in resources] == ["prometheus://available"]


async def _registered_capabilities():
    return await server.mcp.list_tools(), await server.mcp.list_resources()


def test_range_query_validates_time_and_step(monkeypatch):
    set_config(monkeypatch)

    with pytest.raises(ValueError, match="earlier than end"):
        server.query_prometheus_range("up", "200", "100", "1m")
    with pytest.raises(ValueError, match="positive Prometheus duration"):
        server.query_prometheus_range("up", "100", "200", "0s")
    with pytest.raises(ValueError, match="not be empty"):
        server.query_prometheus("  ")
