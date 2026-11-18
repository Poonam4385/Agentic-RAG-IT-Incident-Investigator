import json

from app.mcp_servers import metrics_mcp_server


def test_server_imports():
    assert metrics_mcp_server.mcp is not None


def test_latest_metrics_are_returned_newest_first():
    records = metrics_mcp_server.get_latest_metrics(limit=3)

    assert len(records) == 3
    assert [record["timestamp"] for record in records] == sorted(
        (record["timestamp"] for record in records), reverse=True
    )


def test_metrics_can_be_filtered_by_service():
    records = metrics_mcp_server.get_metrics_by_service("payment-api", limit=3)

    assert len(records) == 3
    assert all(record["service_name"] == "payment-api" for record in records)


def test_cpu_usage_projection():
    records = metrics_mcp_server.get_cpu_usage("auth-service", limit=2)

    assert len(records) == 2
    assert set(records[0]) == {"timestamp", "service_name", "cpu_usage_percent"}


def test_memory_usage_projection():
    records = metrics_mcp_server.get_memory_usage("auth-service", limit=2)

    assert len(records) == 2
    assert set(records[0]) == {"timestamp", "service_name", "memory_usage_percent"}


def test_latency_projection():
    records = metrics_mcp_server.get_latency_metrics("auth-service", limit=2)

    assert len(records) == 2
    assert set(records[0]) == {"timestamp", "service_name", "avg_latency_ms"}


def test_error_metrics_projection():
    records = metrics_mcp_server.get_error_metrics("auth-service", limit=2)

    assert len(records) == 2
    assert set(records[0]) == {
        "timestamp",
        "service_name",
        "request_count",
        "error_count",
    }


def test_database_connection_projection():
    records = metrics_mcp_server.get_database_connections("auth-service", limit=2)

    assert len(records) == 2
    assert set(records[0]) == {"timestamp", "service_name", "db_connections"}


def test_service_summary_calculations():
    records = metrics_mcp_server.get_metrics_by_service("payment-api", limit=500)
    summary = metrics_mcp_server.get_service_summary("payment-api")

    assert summary["record_count"] == len(records)
    assert summary["average_cpu_usage"] == round(
        sum(float(record["cpu_usage_percent"]) for record in records)
        / len(records),
        2,
    )
    assert summary["maximum_cpu_usage"] == max(
        float(record["cpu_usage_percent"]) for record in records
    )
    assert summary["total_requests"] == sum(
        int(record["request_count"]) for record in records
    )
    assert summary["total_errors"] == sum(
        int(record["error_count"]) for record in records
    )


def test_resource_reports_dataset_information_without_labels():
    resource = json.loads(metrics_mcp_server.available_metrics())

    assert resource["dataset"] == "metrics.csv"
    assert resource["record_count"] == 500
    assert resource["available_services"] == [
        "auth-service",
        "database-service",
        "order-service",
        "payment-api",
    ]
    assert resource["timestamp_range"]["start"] == "2026-11-02 10:00:00"
    assert resource["timestamp_range"]["end"] == "2026-11-02 12:04:00"
    assert "scenario_label" not in resource["fields"]
    assert "is_anomaly" not in resource["fields"]


def test_ground_truth_fields_are_never_exposed():
    outputs = [
        metrics_mcp_server.get_latest_metrics(limit=1),
        metrics_mcp_server.get_metrics_by_service("payment-api", limit=1),
        metrics_mcp_server.get_cpu_usage(limit=1),
        metrics_mcp_server.get_memory_usage(limit=1),
        metrics_mcp_server.get_latency_metrics(limit=1),
        metrics_mcp_server.get_error_metrics(limit=1),
        metrics_mcp_server.get_database_connections(limit=1),
        metrics_mcp_server.get_service_summary("payment-api"),
        json.loads(metrics_mcp_server.available_metrics()),
    ]
    serialized = json.dumps(outputs)

    assert "scenario_label" not in serialized
    assert "is_anomaly" not in serialized
    assert '"normal"' not in serialized


def test_unknown_service_returns_empty_records_and_summary():
    assert metrics_mcp_server.get_metrics_by_service("unknown-service") == []
    assert metrics_mcp_server.get_cpu_usage("unknown-service") == []
    assert metrics_mcp_server.get_service_summary("unknown-service") == {
        "service_name": "unknown-service",
        "record_count": 0,
    }
