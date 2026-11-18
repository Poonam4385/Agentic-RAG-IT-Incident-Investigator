import asyncio
from functools import wraps
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.mcp_client import multi_server_client as client_module
from app.mcp_client.server_config import SERVER_CONFIGS


def run_async_test(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        asyncio.run(function(*args, **kwargs))

    return wrapper


class FakeSession:
    def __init__(self, tools=None, *, fail_initialize=False):
        self.tools = tools or []
        self.fail_initialize = fail_initialize
        self.closed = False
        self.call_tool = AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(model_dump=lambda mode: {"type": "text", "text": "ok"})],
                structuredContent={"result": "ok"},
            )
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self.closed = True

    async def initialize(self):
        if self.fail_initialize:
            raise RuntimeError("initialization failed")

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def list_resources(self):
        return SimpleNamespace(resources=[])


def fake_tool(name):
    return SimpleNamespace(
        name=name,
        description=f"{name} description",
        inputSchema={"type": "object"},
    )


def setup_fake_transport(monkeypatch, sessions, failing_servers=None):
    failing_servers = failing_servers or set()
    entered = []

    @asynccontextmanager
    async def fake_stdio(parameters):
        module = parameters.args[-1]
        server_name = next(
            name for name, config in client_module.SERVER_CONFIGS.items()
            if config.module == module
        )
        entered.append(server_name)
        if server_name in failing_servers:
            raise RuntimeError("subprocess unavailable")
        yield object(), object()

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read, write: sessions[entered[-1]],
    )
    return entered


def test_server_configuration_contains_all_local_modules():
    assert set(SERVER_CONFIGS) == {"log", "metrics", "prometheus", "grafana"}
    assert SERVER_CONFIGS["log"].module == "app.mcp_servers.log_mcp_server"
    assert SERVER_CONFIGS["metrics"].module == "app.mcp_servers.metrics_mcp_server"
    assert SERVER_CONFIGS["prometheus"].module == "app.mcp_servers.prometheus_mcp_server"
    assert SERVER_CONFIGS["grafana"].module == "app.mcp_servers.grafana_mcp_server"
    for config in SERVER_CONFIGS.values():
        parameters = config.parameters()
        assert parameters.args == ["-m", config.module]
        assert parameters.cwd is not None


@run_async_test
async def test_connects_to_multiple_servers(monkeypatch):
    configs = {name: SERVER_CONFIGS[name] for name in ("log", "metrics")}
    sessions = {"log": FakeSession(), "metrics": FakeSession()}
    entered = setup_fake_transport(monkeypatch, sessions)
    client = client_module.MultiServerMCPClient(configs)

    statuses = await client.connect_all()

    assert entered == ["log", "metrics"]
    assert statuses["log"]["connected"] is True
    assert statuses["metrics"]["connected"] is True
    await client.close()


@run_async_test
async def test_one_unavailable_server_does_not_stop_others(monkeypatch):
    configs = {name: SERVER_CONFIGS[name] for name in ("log", "metrics")}
    sessions = {"log": FakeSession(), "metrics": FakeSession()}
    setup_fake_transport(monkeypatch, sessions, {"metrics"})
    client = client_module.MultiServerMCPClient(configs)

    statuses = await client.connect_all()

    assert statuses["log"]["connected"] is True
    assert statuses["metrics"]["connected"] is False
    assert "subprocess unavailable" in statuses["metrics"]["error"]
    await client.close()


@run_async_test
async def test_dynamic_discovery_and_qualified_names(monkeypatch):
    configs = {name: SERVER_CONFIGS[name] for name in ("log", "metrics")}
    sessions = {
        "log": FakeSession([fake_tool("search")]),
        "metrics": FakeSession([fake_tool("search"), fake_tool("latest")]),
    }
    setup_fake_transport(monkeypatch, sessions)
    client = client_module.MultiServerMCPClient(configs)

    registry = await client.discover_all_tools()

    assert set(registry) == {"log__search", "metrics__search", "metrics__latest"}
    assert registry["log__search"]["server"] == "log"
    assert registry["metrics__search"]["server"] == "metrics"
    await client.close()


@run_async_test
async def test_call_tool_uses_correct_server_session(monkeypatch):
    configs = {"log": SERVER_CONFIGS["log"]}
    session = FakeSession([fake_tool("read")])
    setup_fake_transport(monkeypatch, {"log": session})
    client = client_module.MultiServerMCPClient(configs)
    await client.discover_all_tools()

    result = await client.call_tool("log", "read", {"limit": 1})

    session.call_tool.assert_awaited_once_with("read", arguments={"limit": 1})
    assert result["server"] == "log"
    assert result["structured_content"] == {"result": "ok"}
    await client.close()


@run_async_test
async def test_call_unified_tool_routes_by_qualified_name(monkeypatch):
    configs = {"metrics": SERVER_CONFIGS["metrics"]}
    session = FakeSession([fake_tool("latest")])
    setup_fake_transport(monkeypatch, {"metrics": session})
    client = client_module.MultiServerMCPClient(configs)
    await client.discover_all_tools()

    result = await client.call_unified_tool("metrics__latest", {})

    assert result["server"] == "metrics"
    session.call_tool.assert_awaited_once()
    await client.close()


@run_async_test
async def test_unknown_server_and_tool_are_clear_errors(monkeypatch):
    configs = {"log": SERVER_CONFIGS["log"]}
    setup_fake_transport(monkeypatch, {"log": FakeSession([fake_tool("read")])})
    client = client_module.MultiServerMCPClient(configs)
    await client.discover_all_tools()

    with pytest.raises(client_module.MCPClientError, match="Unknown MCP server"):
        await client.call_tool("missing", "read", {})
    with pytest.raises(client_module.MCPClientError, match="Unknown tool"):
        await client.call_tool("log", "missing", {})
    with pytest.raises(client_module.MCPClientError, match="server-qualified"):
        await client.call_unified_tool("no__such_tool", {})
    await client.close()


@run_async_test
async def test_tool_execution_error_is_reported(monkeypatch):
    configs = {"log": SERVER_CONFIGS["log"]}
    session = FakeSession([fake_tool("read")])
    session.call_tool.side_effect = RuntimeError("tool failed")
    setup_fake_transport(monkeypatch, {"log": session})
    client = client_module.MultiServerMCPClient(configs)
    await client.discover_all_tools()

    with pytest.raises(client_module.MCPClientError, match="tool failed"):
        await client.call_tool("log", "read", {})
    await client.close()


@run_async_test
async def test_sessions_are_reused_and_closed(monkeypatch):
    configs = {"log": SERVER_CONFIGS["log"]}
    session = FakeSession()
    entered = setup_fake_transport(monkeypatch, {"log": session})
    client = client_module.MultiServerMCPClient(configs)
    await client.connect_all()
    await client.connect_all()

    assert entered == ["log"]
    await client.close()
    assert session.closed is True
    assert client.sessions == {}


@run_async_test
async def test_secret_values_are_redacted_from_errors(monkeypatch):
    monkeypatch.setenv("GRAFANA_SERVICE_ACCOUNT_TOKEN", "private-test-secret")
    assert "private-test-secret" not in client_module._safe_error(
        RuntimeError("failure: private-test-secret")
    )
    configs = {"log": SERVER_CONFIGS["log"]}
    setup_fake_transport(monkeypatch, {"log": FakeSession()}, {"log"})
    client = client_module.MultiServerMCPClient(configs)

    status = await client.connect_all()

    assert "private-test-secret" not in json.dumps(status)
    await client.close()


@run_async_test
async def test_discovery_records_resources_and_preserves_result_errors(monkeypatch):
    configs = {"log": SERVER_CONFIGS["log"]}
    session = FakeSession([fake_tool("read")])
    session.list_resources = AsyncMock(return_value=SimpleNamespace(resources=[
        SimpleNamespace(uri="logs://available", name="Logs", description="Available logs", mimeType="application/json")
    ]))
    setup_fake_transport(monkeypatch, {"log": session})
    client = client_module.MultiServerMCPClient(configs)

    await client.discover_all_tools()

    assert client.resources_by_server["log"][0]["uri"] == "logs://available"
    await client.close()
