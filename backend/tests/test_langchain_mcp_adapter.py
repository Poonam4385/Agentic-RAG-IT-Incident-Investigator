import asyncio
from functools import wraps
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from app.mcp_client.langchain_adapter import (
    LangChainAdapterError,
    LangChainMCPAdapter,
    get_langchain_tools,
)
from app.mcp_client.multi_server_client import MCPClientError


def run_async_test(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        asyncio.run(function(*args, **kwargs))

    return wrapper


def definition(
    server: str,
    name: str,
    *,
    description: str = "MCP tool description",
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "qualified_name": f"{server}__{name}",
        "server": server,
        "name": name,
        "description": description,
        "input_schema": schema or {"type": "object", "properties": {}},
    }


class FakeClient:
    def __init__(self, definitions, result=None, error=None):
        self.definitions = {
            item["qualified_name"]: item for item in definitions
        }
        self.result = result
        self.error = error
        self.discover_all_tools = AsyncMock(return_value=self.definitions)
        self.call_tool = AsyncMock(side_effect=self._call_tool)
        self.connected_servers = set(
            item["server"] for item in definitions
        )

    async def _call_tool(self, server_name, tool_name, arguments):
        if server_name not in self.connected_servers:
            raise MCPClientError(f"MCP server '{server_name}' is not connected.")
        if self.error:
            raise self.error
        if self.result is not None:
            return self.result
        return {
            "server": server_name,
            "tool": tool_name,
            "is_error": False,
            "content": [{"type": "text", "text": "ok"}],
            "structured_content": {"result": "ok"},
        }


@run_async_test
async def test_dynamic_mcp_tool_discovery():
    client = FakeClient([definition("log", "read")])

    tools = await get_langchain_tools(client)

    client.discover_all_tools.assert_awaited_once()
    assert [tool.name for tool in tools] == ["log__read"]


@run_async_test
async def test_converts_discovered_definition_to_langchain_tool():
    schema = {
        "type": "object",
        "properties": {"keyword": {"type": "string"}},
        "required": ["keyword"],
    }
    client = FakeClient([definition("log", "search", schema=schema)])

    tool = (await get_langchain_tools(client))[0]

    assert tool.name == "log__search"
    assert tool.metadata["server"] == "log"
    assert tool.metadata["mcp_tool_name"] == "search"


@run_async_test
async def test_preserves_tool_description_and_original_input_schema():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "PromQL expression"}
        },
        "required": ["query"],
    }
    tool_definition = definition(
        "prometheus", "query", description="Run a PromQL query.", schema=schema
    )
    client = FakeClient([tool_definition])

    tool = (await get_langchain_tools(client))[0]

    assert tool.description == "Run a PromQL query."
    assert tool.metadata["mcp_input_schema"] == schema
    assert tool.args_schema.model_fields["query"].description == "PromQL expression"


@run_async_test
async def test_required_and_optional_fields_are_preserved():
    schema = {
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "Term to find"},
            "limit": {"type": "integer", "default": 20},
            "enabled": {"type": "boolean", "default": True},
        },
        "required": ["keyword"],
    }
    client = FakeClient([definition("log", "search", schema=schema)])
    tool = (await get_langchain_tools(client))[0]
    fields = tool.args_schema.model_fields

    assert fields["keyword"].is_required()
    assert fields["keyword"].annotation is str
    assert fields["keyword"].description == "Term to find"
    assert not fields["limit"].is_required()
    assert fields["limit"].default == 20
    assert fields["limit"].annotation is int
    assert not fields["enabled"].is_required()
    assert fields["enabled"].default is True
    assert fields["enabled"].annotation is bool


@run_async_test
async def test_optional_nullable_and_enum_types_are_preserved():
    schema = {
        "type": "object",
        "properties": {
            "service": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
            },
            "level": {"type": "string", "enum": ["INFO", "ERROR"]},
        },
        "required": ["level"],
    }
    tool = (await get_langchain_tools(FakeClient([
        definition("log", "filter", schema=schema)
    ])))[0]

    assert tool.args_schema.model_fields["service"].default is None
    assert tool.args_schema.model_fields["level"].is_required()
    assert tool.args_schema.model_json_schema()["properties"]["level"]["enum"] == [
        "INFO",
        "ERROR",
    ]


@run_async_test
async def test_empty_input_schema_is_supported():
    client = FakeClient([definition("grafana", "health")])
    tool = (await get_langchain_tools(client))[0]

    assert tool.args == {}
    result = await tool.ainvoke({})

    assert result["structured_content"] == {"result": "ok"}
    client.call_tool.assert_awaited_once_with("grafana", "health", {})


@run_async_test
async def test_server_qualified_names_prevent_cross_server_collisions():
    client = FakeClient([
        definition("log", "search"),
        definition("metrics", "search"),
    ])

    tools = await get_langchain_tools(client)

    assert {tool.name for tool in tools} == {"log__search", "metrics__search"}


@run_async_test
async def test_duplicate_qualified_name_is_rejected():
    client = FakeClient([
        definition("log", "search"),
        definition("log", "search"),
    ])
    client.discover_all_tools.return_value = {
        "one": client.definitions["log__search"],
        "two": client.definitions["log__search"],
    }

    with pytest.raises(LangChainAdapterError, match="Duplicate server-qualified"):
        await get_langchain_tools(client)


@run_async_test
async def test_tool_invocation_routes_to_associated_server():
    client = FakeClient([definition("metrics", "latest")])
    tool = (await get_langchain_tools(client))[0]

    await tool.ainvoke({})

    client.call_tool.assert_awaited_once_with("metrics", "latest", {})


@run_async_test
async def test_successful_async_tool_invocation_returns_mcp_result():
    schema = {
        "type": "object",
        "properties": {
            "keyword": {"type": "string"},
            "limit": {"type": "integer", "default": 5},
        },
        "required": ["keyword"],
    }
    client = FakeClient([definition("log", "search", schema=schema)])
    tool = (await get_langchain_tools(client))[0]

    result = await tool.ainvoke({"keyword": "timeout"})

    assert result["server"] == "log"
    assert result["tool"] == "search"
    client.call_tool.assert_awaited_once_with(
        "log", "search", {"keyword": "timeout", "limit": 5}
    )


@run_async_test
async def test_invalid_arguments_are_rejected_before_mcp_call():
    schema = {
        "type": "object",
        "properties": {"limit": {"type": "integer"}},
        "required": ["limit"],
    }
    client = FakeClient([definition("metrics", "latest", schema=schema)])
    tool = (await get_langchain_tools(client))[0]

    with pytest.raises((ValidationError, ToolException)):
        await tool.ainvoke({"limit": "not-an-integer"})
    assert client.call_tool.await_count == 0


@run_async_test
async def test_disconnected_server_fails_without_fabricated_result():
    client = FakeClient([definition("grafana", "health")])
    client.connected_servers.clear()
    tool = (await get_langchain_tools(client))[0]

    with pytest.raises(ToolException, match="not connected"):
        await tool.ainvoke({})


@run_async_test
async def test_mcp_execution_failure_is_reported():
    client = FakeClient(
        [definition("prometheus", "query")],
        error=MCPClientError("connection was closed"),
    )
    tool = (await get_langchain_tools(client))[0]

    with pytest.raises(ToolException, match="connection was closed"):
        await tool.ainvoke({})


@run_async_test
async def test_mcp_error_result_is_not_returned_as_success():
    client = FakeClient([definition("log", "read")])
    client.result = {
        "server": "log",
        "tool": "read",
        "is_error": True,
        "content": [{"type": "text", "text": "MCP returned an error"}],
        "structured_content": None,
    }
    tool = (await get_langchain_tools(client))[0]

    with pytest.raises(ToolException, match="returned an error"):
        await tool.ainvoke({})


@run_async_test
async def test_secret_values_are_redacted_from_tool_output(monkeypatch):
    secret = "sample-secret-token"
    monkeypatch.setenv("GRAFANA_SERVICE_ACCOUNT_TOKEN", secret)
    client = FakeClient([definition("grafana", "health")])
    client.result = {
        "server": "grafana",
        "tool": "health",
        "is_error": False,
        "content": [{"type": "text", "text": f"token={secret}"}],
        "structured_content": {"value": secret},
    }
    tool = (await get_langchain_tools(client))[0]

    result = await tool.ainvoke({})

    assert secret not in str(result)
    assert "[REDACTED]" in str(result)


@run_async_test
async def test_malformed_input_schema_is_rejected():
    client = FakeClient([definition(
        "log",
        "bad",
        schema={"type": "array", "items": {"type": "string"}},
    )])

    with pytest.raises(LangChainAdapterError, match="object input schema"):
        await get_langchain_tools(client)
