import asyncio
from datetime import datetime, timezone

from app.agents.evidence_aggregation_agent import EvidenceAggregationAgent
from app.agents.grafana_analysis_agent import GrafanaAnalysisAgent
from app.agents.historical_rag_agent import HistoricalRAGAgent
from app.agents.log_analysis_agent import LogAnalysisAgent
from app.agents.metrics_analysis_agent import MetricsAnalysisAgent
from app.agents.prometheus_analysis_agent import PrometheusAnalysisAgent
from app.mcp_client.langchain_adapter import LangChainMCPAdapter
from app.schemas import Evidence, IncidentRequest
from app.graph.state import create_initial_state, merge_execution_metadata


def _tool(server, name, properties=None, required=None):
    return {
        f"{server}__{name}": {
            "server": server,
            "name": name,
            "description": f"Read-only {name}",
            "input_schema": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        }
    }


class FakeMCPClient:
    def __init__(self, tool_definitions, responses=None):
        self.tool_definitions = tool_definitions
        self.responses = responses or {}
        self.calls = []
        self.discovery_count = 0
        self.connection_status = {
            name: {"connected": True, "error": None}
            for name in ("log", "metrics", "prometheus", "grafana")
        }

    async def discover_all_tools(self):
        self.discovery_count += 1
        return self.tool_definitions

    async def call_tool(self, server_name, tool_name, arguments):
        self.calls.append((server_name, tool_name, arguments))
        value = self.responses.get((server_name, tool_name), [])
        if isinstance(value, Exception):
            raise value
        if callable(value):
            value = value(arguments)
        return {
            "server": server_name,
            "tool": tool_name,
            "is_error": False,
            "content": [],
            "structured_content": {"result": value},
        }


def _adapter(responses=None):
    definitions = {}
    definitions.update(
        _tool(
            "log",
            "search_logs",
            {"keyword": {"type": "string"}, "limit": {"type": "integer"}},
            ["keyword"],
        )
    )
    definitions.update(
        _tool(
            "log",
            "get_error_logs",
            {"limit": {"type": "integer"}},
        )
    )
    definitions.update(
        _tool(
            "log",
            "filter_logs_by_level",
            {"level": {"type": "string"}, "limit": {"type": "integer"}},
            ["level"],
        )
    )
    for name in (
        "get_latest_metrics",
        "get_metrics_by_service",
        "get_cpu_usage",
        "get_memory_usage",
        "get_latency_metrics",
        "get_error_metrics",
        "get_database_connections",
    ):
        definitions.update(
            _tool(
                "metrics",
                name,
                {
                    "service_name": {"type": ["string", "null"]},
                    "limit": {"type": "integer"},
                },
                ["service_name"] if name == "get_metrics_by_service" else [],
            )
        )
    definitions.update(
        _tool(
            "prometheus",
            "query_prometheus",
            {"query": {"type": "string"}, "time": {"type": ["string", "null"]}},
            ["query"],
        )
    )
    definitions.update(
        _tool(
            "prometheus",
            "query_prometheus_range",
            {
                "query": {"type": "string"},
                "start": {"type": "string"},
                "end": {"type": "string"},
                "step": {"type": "string"},
            },
            ["query", "start", "end", "step"],
        )
    )
    for name in ("get_prometheus_alerts", "get_prometheus_targets"):
        definitions.update(_tool("prometheus", name))
    for name in ("list_alert_rules", "get_alert_instances"):
        definitions.update(_tool("grafana", name))
    definitions.update(
        _tool(
            "grafana",
            "search_dashboards",
            {"query": {"type": "string"}},
            ["query"],
        )
    )
    definitions.update(
        _tool(
            "grafana",
            "get_dashboard",
            {"uid": {"type": "string"}},
            ["uid"],
        )
    )
    return LangChainMCPAdapter(FakeMCPClient(definitions, responses))


def _state(**values):
    request_values = {
        "description": "checkout service errors after deployment",
        "affected_service": "checkout",
    }
    request_values.update(values.pop("request", {}))
    state = create_initial_state(IncidentRequest(**request_values))
    state.update(values)
    return state


def test_historical_rag_creates_historical_evidence_and_matches():
    async def answer(query, top_k):
        assert "service: checkout" in query
        assert top_k == 5
        return {
            "answer": "A historical checkout incident involved database timeouts.",
            "sources": ["chunk-1"],
            "retrieved_documents": [
                {
                    "chunk_id": "chunk-1",
                    "text": "Historical database timeout.",
                    "metadata": {
                        "incident_id": "INC-OLD",
                        "scenario_label": "must not leak",
                        "service": "checkout",
                        "timestamp": "2024-01-01T00:00:00Z",
                    },
                }
            ],
        }

    update = asyncio.run(HistoricalRAGAgent(answer_fn=answer).run(_state()))

    assert len(update["historical_evidence"]) == 1
    item = update["historical_evidence"][0]
    assert item.evidence_classification == "historical"
    assert item.source_type == "historical_rag"
    assert update["historical_incident_matches"][0]["chunk_id"] == "chunk-1"
    assert "scenario_label" not in item.metadata
    assert update["execution_metadata"]["historical_rag"]["status"] == "completed"


def test_historical_rag_empty_result_creates_gap_not_fabricated_evidence():
    def no_results(query, top_k):
        return {
            "answer": f"No matching historical documents for {query} with top_k={top_k}.",
            "sources": [],
            "retrieved_documents": [],
        }

    agent = HistoricalRAGAgent(
        answer_fn=no_results
    )

    update = asyncio.run(agent.run(_state()))

    assert update["historical_evidence"] == []
    assert update["evidence_gaps"][0].missing_sources == ["historical_rag"]
    assert update["execution_metadata"]["historical_rag"]["status"] == "no_evidence"


def test_log_agent_routes_calls_and_preserves_current_log_records():
    row = {
        "dataset": "api",
        "level": "ERROR",
        "service": "checkout",
        "timestamp": "2025-01-01T12:00:00Z",
        "message": "database timeout",
        "scenario_label": "test-only",
        "is_anomaly": "true",
    }
    adapter = _adapter(
        {
            ("log", "search_logs"): [row],
            ("log", "get_error_logs"): [row],
            ("log", "filter_logs_by_level"): [],
        }
    )

    update = asyncio.run(LogAnalysisAgent(adapter).run(_state()))

    assert [call[1] for call in adapter.client.calls] == [
        "search_logs",
        "get_error_logs",
        "filter_logs_by_level",
    ]
    assert len(update["log_evidence"]) == 1
    assert update["log_evidence"][0].evidence_classification == "current"
    assert update["log_evidence"][0].service == "checkout"
    assert "scenario_label" not in update["log_evidence"][0].raw_reference


def test_metrics_agent_collects_supported_fields_and_discloses_time_filter_limit():
    sample = {
        "timestamp": "2025-01-01T12:00:00Z",
        "service_name": "checkout",
        "cpu_usage_percent": "0",
        "memory_usage_percent": "40",
        "avg_latency_ms": "12",
        "request_count": "100",
        "error_count": "0",
        "db_connections": "3",
        "scenario_label": "removed",
        "is_anomaly": "false",
    }
    responses = {
        ("metrics", "get_latest_metrics"): [sample],
        ("metrics", "get_metrics_by_service"): [sample],
        ("metrics", "get_cpu_usage"): [{"timestamp": sample["timestamp"], "service_name": "checkout", "cpu_usage_percent": "0"}],
        ("metrics", "get_memory_usage"): [],
        ("metrics", "get_latency_metrics"): [],
        ("metrics", "get_error_metrics"): [],
        ("metrics", "get_database_connections"): [],
    }
    adapter = _adapter(responses)
    state = _state(
        request={
            "start_time": datetime(2025, 1, 1, tzinfo=timezone.utc),
            "end_time": datetime(2025, 1, 2, tzinfo=timezone.utc),
        }
    )

    update = asyncio.run(MetricsAnalysisAgent(adapter).run(state))

    assert len(update["metrics_evidence"]) == 1
    item = update["metrics_evidence"][0]
    assert item.evidence_classification == "current"
    assert item.raw_reference["cpu_usage_percent"] == "0"
    assert "scenario_label" not in item.raw_reference
    assert "do not filter" in " ".join(update["warnings"])
    assert {call[1] for call in adapter.client.calls} >= {
        "get_latest_metrics",
        "get_metrics_by_service",
        "get_cpu_usage",
        "get_memory_usage",
        "get_latency_metrics",
        "get_error_metrics",
        "get_database_connections",
    }


def test_prometheus_agent_uses_incident_range_and_alert_sources():
    responses = {
        ("prometheus", "query_prometheus"): {
            "resultType": "vector",
            "result": [{"metric": {"job": "checkout"}, "value": [1735732800, "1"]}],
        },
        ("prometheus", "query_prometheus_range"): {
            "resultType": "matrix",
            "result": [{"metric": {"job": "checkout"}, "values": [[1735732800, "1"]]}],
        },
        ("prometheus", "get_prometheus_alerts"): [
            {"alertName": "CheckoutUnavailable", "state": "firing", "activeAt": "2025-01-01T12:00:00Z", "labels": {"severity": "critical"}}
        ],
        ("prometheus", "get_prometheus_targets"): [],
    }
    adapter = _adapter(responses)
    state = _state(
        request={
            "start_time": datetime(2025, 1, 1, tzinfo=timezone.utc),
            "end_time": datetime(2025, 1, 2, tzinfo=timezone.utc),
        }
    )

    update = asyncio.run(PrometheusAnalysisAgent(adapter).run(state))

    assert len(update["prometheus_evidence"]) == 3
    assert all(item.evidence_classification == "current" for item in update["prometheus_evidence"])
    range_call = next(call for call in adapter.client.calls if call[1] == "query_prometheus_range")
    assert range_call[2]["query"] == "up"
    assert range_call[2]["step"] == "1m"


def test_grafana_agent_searches_dashboards_and_gets_details_and_alerts():
    responses = {
        ("grafana", "search_dashboards"): [{"uid": "dash-1", "title": "Checkout"}],
        ("grafana", "get_dashboard"): {"uid": "dash-1", "title": "Checkout", "panels": []},
        ("grafana", "list_alert_rules"): [{"uid": "rule-1", "title": "High error rate"}],
        ("grafana", "get_alert_instances"): [{"alert_name": "CheckoutError", "status": "firing"}],
    }
    adapter = _adapter(responses)

    update = asyncio.run(GrafanaAnalysisAgent(adapter).run(_state()))

    called = {call[1] for call in adapter.client.calls}
    assert {"search_dashboards", "get_dashboard", "list_alert_rules", "get_alert_instances"} <= called
    assert len(update["grafana_evidence"]) == 4
    assert all(item.evidence_classification == "current" for item in update["grafana_evidence"])


def test_unavailable_mcp_server_returns_gap_and_error_without_evidence():
    adapter = _adapter()
    adapter.client.connection_status["log"] = {
        "connected": False,
        "error": "connection refused",
    }

    update = asyncio.run(LogAnalysisAgent(adapter).run(_state()))

    assert update["log_evidence"] == []
    assert update["errors"]
    assert update["evidence_gaps"]
    assert update["execution_metadata"]["log_analysis"]["status"] == "failed"


def test_tool_error_is_reported_without_fabricated_evidence():
    adapter = _adapter(
        {
            ("log", "search_logs"): RuntimeError("query failed"),
            ("log", "get_error_logs"): RuntimeError("query failed"),
            ("log", "filter_logs_by_level"): RuntimeError("query failed"),
        }
    )

    update = asyncio.run(LogAnalysisAgent(adapter).run(_state()))

    assert update["log_evidence"] == []
    assert len(update["errors"]) == 3
    assert update["execution_metadata"]["log_analysis"]["status"] == "failed"


def test_parallel_specialists_share_one_discovery_and_preserve_sources():
    adapter = _adapter(
        {
            ("log", "search_logs"): [],
            ("log", "get_error_logs"): [],
            ("log", "filter_logs_by_level"): [],
            ("metrics", "get_latest_metrics"): [],
            ("metrics", "get_cpu_usage"): [],
            ("metrics", "get_memory_usage"): [],
            ("metrics", "get_latency_metrics"): [],
            ("metrics", "get_error_metrics"): [],
            ("metrics", "get_database_connections"): [],
        }
    )

    async def run_parallel():
        return await asyncio.gather(
            LogAnalysisAgent(adapter).run(_state()),
            MetricsAnalysisAgent(adapter).run(_state()),
        )

    asyncio.run(run_parallel())

    assert adapter.client.discovery_count == 1


def test_empty_operational_results_are_explicit_and_not_failures():
    adapter = _adapter()

    async def run_parallel():
        return await asyncio.gather(
            LogAnalysisAgent(adapter).run(_state()),
            MetricsAnalysisAgent(adapter).run(_state()),
            PrometheusAnalysisAgent(adapter).run(_state()),
            GrafanaAnalysisAgent(adapter).run(_state()),
        )

    updates = asyncio.run(run_parallel())
    evidence_keys = (
        "log_evidence",
        "metrics_evidence",
        "prometheus_evidence",
        "grafana_evidence",
    )
    for update, evidence_key in zip(updates, evidence_keys):
        assert update[evidence_key] == []
        assert update["evidence_gaps"]
        assert update["execution_metadata"][
            next(iter(update["execution_metadata"]))
        ]["status"] == "no_evidence"


def test_evidence_aggregation_keeps_historical_and_current_classification():
    state = _state()
    historical = Evidence(
        evidence_id="hist-1",
        source_type="historical_rag",
        source_name="RAG",
        description="Historical observation.",
    )
    current = Evidence(
        evidence_id="log-1",
        source_type="application_logs",
        source_name="Logs",
        description="Current log record.",
    )
    state["historical_evidence"] = [historical]
    state["log_evidence"] = [current]

    result = EvidenceAggregationAgent().run(state)

    assert [item.evidence_classification for item in result["consolidated_evidence"]] == [
        "historical",
        "current",
    ]
    assert result["current_stage"] == "evidence_aggregated"


def test_execution_metadata_reducer_combines_agents_and_retries_idempotently():
    first = {"log_analysis": {"status": "completed"}}
    second = {"metrics_analysis": {"status": "no_evidence"}}

    merged = merge_execution_metadata(first, second)
    retried = merge_execution_metadata(merged, {"log_analysis": {"status": "failed"}})

    assert merged == {
        "log_analysis": {"status": "completed"},
        "metrics_analysis": {"status": "no_evidence"},
    }
    assert retried == {
        "log_analysis": {"status": "failed"},
        "metrics_analysis": {"status": "no_evidence"},
    }
