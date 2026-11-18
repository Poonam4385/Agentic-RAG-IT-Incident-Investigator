from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.logs import LogQueryResponse
from app.services.log_service import LogService, LogServiceError


def _result():
    return LogQueryResponse(
        logs=[
            {
                "id": "payment_api_logs.csv:req-1",
                "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "level": "ERROR",
                "service": "payment-api",
                "message": "A payment request failed.",
                "source": "payment_api_logs.csv",
                "raw": {"request_id": "req-1"},
            }
        ],
        total=1,
        limit=20,
        services=["apache", "payment-api"],
    )


class MockLogService:
    def __init__(self, *, failure=None):
        self.failure = failure
        self.calls = []

    async def query(self, **filters):
        self.calls.append(filters)
        if self.failure:
            raise self.failure
        return _result()


def test_get_logs_returns_validated_records_and_service_list():
    service = MockLogService()
    client = TestClient(create_app(log_service=service))

    response = client.get("/api/v1/logs")

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["logs"][0]["service"] == "payment-api"
    assert response.json()["services"] == ["apache", "payment-api"]
    assert service.calls == [
        {
            "service": None,
            "level": None,
            "search": None,
            "start_time": None,
            "end_time": None,
            "limit": 200,
        }
    ]


def test_get_logs_passes_filters_and_time_window_to_service():
    service = MockLogService()
    client = TestClient(create_app(log_service=service))

    response = client.get(
        "/api/v1/logs",
        params={
            "service": "payment-api",
            "level": "error",
            "search": "timeout",
            "from": "2026-01-01T00:00:00Z",
            "to": "2026-01-02T00:00:00Z",
            "limit": 15,
        },
    )

    assert response.status_code == 200
    call = service.calls[0]
    assert call["service"] == "payment-api"
    assert call["level"] == "error"
    assert call["search"] == "timeout"
    assert call["start_time"] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert call["end_time"] == datetime(2026, 1, 2, tzinfo=timezone.utc)
    assert call["limit"] == 15


def test_get_logs_rejects_invalid_time_range_without_querying_service():
    service = MockLogService()
    client = TestClient(create_app(log_service=service))

    response = client.get(
        "/api/v1/logs",
        params={
            "from": "2026-02-01T00:00:00Z",
            "to": "2026-01-01T00:00:00Z",
        },
    )

    assert response.status_code == 422
    assert service.calls == []


def test_log_source_failure_returns_safe_error():
    service = MockLogService(failure=LogServiceError("secret-token"))
    client = TestClient(create_app(log_service=service))

    response = client.get("/api/v1/logs")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "logs_unavailable"
    assert "secret-token" not in response.text


def test_log_service_accepts_structured_mcp_response(monkeypatch):
    class MockMCPClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return None

        async def call_tool(self, server_name, tool_name, arguments):
            assert server_name == "log"
            assert tool_name == "query_logs"
            assert arguments == {"limit": 200}
            return {
                "is_error": False,
                "structured_content": _result().model_dump(mode="json"),
            }

    monkeypatch.setattr(
        "app.services.log_service.MultiServerMCPClient",
        lambda server_configs: MockMCPClient(),
    )
    client = TestClient(create_app(log_service=LogService()))

    response = client.get("/api/v1/logs")

    assert response.status_code == 200
    assert response.json()["logs"][0]["id"] == "payment_api_logs.csv:req-1"
