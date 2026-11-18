from fastapi.testclient import TestClient

from app.config import API_VERSION, APP_NAME
from app.main import create_app


def test_health_and_readiness_report_application_only():
    client = TestClient(create_app())

    health = client.get("/api/v1/health")
    readiness = client.get("/api/v1/ready")

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "application": APP_NAME,
        "api_version": API_VERSION,
    }
    assert readiness.status_code == 200
    assert readiness.json() == {
        "status": "ready",
        "application": APP_NAME,
        "checks": {"application": "ready"},
    }


def test_openapi_documents_api_routes():
    client = TestClient(create_app())

    docs = client.get("/docs")
    response = client.get("/openapi.json")

    assert docs.status_code == 200
    assert response.status_code == 200
    assert "/api/v1/health" in response.json()["paths"]
    assert "/api/v1/ready" in response.json()["paths"]
    assert "/api/v1/investigations" in response.json()["paths"]
