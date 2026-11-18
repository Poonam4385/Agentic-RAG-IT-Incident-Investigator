import json

import pytest

from app.mcp_servers import log_mcp_server


def test_server_imports():
    assert log_mcp_server.mcp is not None


def test_recent_logs_return_newest_records():
    records = log_mcp_server.get_recent_logs(limit=3)

    assert len(records) == 3
    assert all("dataset" in record for record in records)
    timestamps = [
        log_mcp_server._parse_timestamp(record.get("timestamp") or record["Time"])
        for record in records
    ]
    assert timestamps == sorted(timestamps, reverse=True)


def test_keyword_search_returns_matching_records():
    records = log_mcp_server.search_logs("stripe_mock", limit=5)

    assert records
    assert all(
        "stripe_mock" in " ".join(str(value) for value in record.values()).casefold()
        for record in records
    )


def test_severity_filter_is_case_insensitive():
    records = log_mcp_server.filter_logs_by_level("error", limit=10)

    assert records
    assert all(
        (record.get("level") or record.get("Level")).casefold() == "error"
        for record in records
    )


def test_error_log_retrieval_returns_error_records():
    records = log_mcp_server.get_error_logs(limit=10)

    assert records
    assert all(
        (record.get("level") or record.get("Level")).casefold() == "error"
        or record.get("error_code")
        or record.get("error_message")
        for record in records
    )


def test_resource_reports_local_dataset_fields_and_counts():
    resource = json.loads(log_mcp_server.available_logs())
    datasets = {dataset["name"]: dataset for dataset in resource["datasets"]}

    assert datasets["payment_api_logs.csv"]["record_count"] == 5000
    assert "timestamp" in datasets["payment_api_logs.csv"]["fields"]
    assert datasets["Apache_log.csv"]["record_count"] == 2000
    assert "Content" in datasets["Apache_log.csv"]["fields"]
    assert all("service" not in dataset["fields"] for dataset in datasets.values())


def test_search_with_no_matches_returns_empty_list():
    assert log_mcp_server.search_logs("no-such-log-entry-5f71a0", limit=10) == []


def test_query_logs_returns_normalized_records_and_service_options():
    result = log_mcp_server.query_logs(service="payment-api", limit=3)

    assert result["total"] >= len(result["logs"])
    assert len(result["logs"]) == 3
    assert "payment-api" in result["services"]
    assert all(record["service"] == "payment-api" for record in result["logs"])
    assert all(
        {"id", "timestamp", "level", "message", "source", "raw"} <= record.keys()
        for record in result["logs"]
    )


def test_query_logs_applies_search_and_level_filters():
    result = log_mcp_server.query_logs(
        level="error",
        search="stripe_mock",
        limit=10,
    )

    assert result["logs"]
    assert all(record["level"].casefold() == "error" for record in result["logs"])
    assert all(
        "stripe_mock" in json.dumps(record["raw"]).casefold()
        for record in result["logs"]
    )


def test_query_logs_rejects_reversed_time_ranges():
    with pytest.raises(ValueError, match="start_time"):
        log_mcp_server.query_logs(
            start_time="2026-02-01T00:00:00Z",
            end_time="2026-01-01T00:00:00Z",
        )


def test_unsupported_severity_has_clear_error():
    with pytest.raises(ValueError, match="Available levels"):
        log_mcp_server.filter_logs_by_level("CRITICAL")
