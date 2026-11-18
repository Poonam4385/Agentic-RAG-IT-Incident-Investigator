"""Lifecycle and unified tool access for multiple MCP stdio servers."""

import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult

from app.mcp_client.server_config import SERVER_CONFIGS, MCPServerConfig


class MCPClientError(RuntimeError):
    """A safe error raised by the multi-server MCP client."""


def _known_secrets() -> tuple[str, ...]:
    secret_names = (
        "PROMETHEUS_BEARER_TOKEN",
        "PROMETHEUS_USERNAME",
        "PROMETHEUS_BEARER_PASSWORD",
        "GRAFANA_SERVICE_ACCOUNT_TOKEN",
    )
    env_file = Path(__file__).resolve().parents[2] / ".env"
    file_values = dotenv_values(env_file)
    secrets = {
        value
        for name in secret_names
        if (value := os.environ.get(name) or file_values.get(name))
    }
    return tuple(secrets)


def _safe_error(error: Exception) -> str:
    message = str(error) or error.__class__.__name__
    for secret in _known_secrets():
        message = message.replace(secret, "[REDACTED]")
    return f"{error.__class__.__name__}: {message}"


def _serialize_content(result: CallToolResult) -> list[dict[str, Any]]:
    serialized = []
    for item in result.content:
        if hasattr(item, "model_dump"):
            serialized.append(item.model_dump(mode="json"))
        else:
            serialized.append({"type": "unknown"})
    return serialized


class MultiServerMCPClient:
    """Connect to configured MCP servers and expose their tools uniformly."""

    def __init__(
        self, server_configs: dict[str, MCPServerConfig] | None = None
    ) -> None:
        self.server_configs = server_configs or SERVER_CONFIGS
        self.sessions: dict[str, ClientSession] = {}
        self._stacks: dict[str, AsyncExitStack] = {}
        self.connection_status: dict[str, dict[str, Any]] = {
            name: {"connected": False, "error": "Not connected."}
            for name in self.server_configs
        }
        self.tool_registry: dict[str, dict[str, Any]] = {}
        self.resources_by_server: dict[str, list[dict[str, Any]]] = {}

    async def connect_all(self) -> dict[str, dict[str, Any]]:
        """Connect to each server independently and retain successful sessions."""
        for name, config in self.server_configs.items():
            if name in self.sessions:
                self.connection_status[name] = {"connected": True, "error": None}
                continue

            stack = AsyncExitStack()
            try:
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(config.parameters())
                )
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
            except Exception as exc:
                error = _safe_error(exc)
                try:
                    await stack.aclose()
                except Exception as cleanup_error:
                    error = f"{error}; cleanup failed: {_safe_error(cleanup_error)}"
                self.connection_status[name] = {
                    "connected": False,
                    "error": error,
                }
                continue

            self._stacks[name] = stack
            self.sessions[name] = session
            self.connection_status[name] = {"connected": True, "error": None}
        return {name: status.copy() for name, status in self.connection_status.items()}

    async def discover_all_tools(self) -> dict[str, dict[str, Any]]:
        """Discover tools and resources, qualifying tool names by server."""
        await self.connect_all()
        registry: dict[str, dict[str, Any]] = {}
        resources_by_server: dict[str, list[dict[str, Any]]] = {}

        for server_name, session in self.sessions.items():
            try:
                tool_result = await session.list_tools()
            except Exception as exc:
                self.connection_status[server_name] = {
                    "connected": False,
                    "error": _safe_error(exc),
                }
                continue

            for tool in tool_result.tools:
                qualified_name = f"{server_name}__{tool.name}"
                registry[qualified_name] = {
                    "qualified_name": qualified_name,
                    "server": server_name,
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.inputSchema,
                }
            try:
                resource_result = await session.list_resources()
            except Exception as exc:
                self.connection_status[server_name]["resource_error"] = _safe_error(
                    exc
                )
                resources_by_server[server_name] = []
            else:
                resources_by_server[server_name] = [
                    {
                        "uri": str(resource.uri),
                        "name": resource.name,
                        "description": resource.description,
                        "mime_type": resource.mimeType,
                    }
                    for resource in resource_result.resources
                ]

        self.tool_registry = registry
        self.resources_by_server = resources_by_server
        return registry.copy()

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Call a discovered tool on the session belonging to its server."""
        if server_name not in self.server_configs:
            raise MCPClientError(f"Unknown MCP server: {server_name}.")
        if server_name not in self.sessions:
            status = self.connection_status.get(server_name, {})
            detail = status.get("error") or "No active session."
            raise MCPClientError(f"MCP server '{server_name}' is not connected: {detail}")

        qualified_name = f"{server_name}__{tool_name}"
        if qualified_name not in self.tool_registry:
            await self.discover_all_tools()
        if qualified_name not in self.tool_registry:
            raise MCPClientError(
                f"Unknown tool '{tool_name}' on MCP server '{server_name}'."
            )

        try:
            result = await self.sessions[server_name].call_tool(
                tool_name, arguments=arguments
            )
        except Exception as exc:
            raise MCPClientError(
                f"Tool '{qualified_name}' failed: {_safe_error(exc)}"
            ) from exc

        return {
            "server": server_name,
            "tool": tool_name,
            "is_error": result.isError,
            "content": _serialize_content(result),
            "structured_content": result.structuredContent,
        }

    async def call_unified_tool(
        self, qualified_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Call a tool by its server-qualified registry name."""
        if qualified_name not in self.tool_registry:
            raise MCPClientError(f"Unknown server-qualified MCP tool: {qualified_name}.")
        tool = self.tool_registry[qualified_name]
        return await self.call_tool(tool["server"], tool["name"], arguments)

    async def close(self) -> None:
        """Close all server sessions and subprocess transports."""
        for name in reversed(list(self._stacks)):
            stack = self._stacks.pop(name)
            try:
                await stack.aclose()
            except Exception as exc:
                self.connection_status[name] = {
                    "connected": False,
                    "error": _safe_error(exc),
                }
            else:
                self.connection_status[name] = {"connected": False, "error": None}
        self.sessions.clear()
        self.tool_registry.clear()
        self.resources_by_server.clear()

    async def __aenter__(self) -> "MultiServerMCPClient":
        await self.connect_all()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()


async def discover_all_tools() -> dict[str, dict[str, Any]]:
    """Connect, discover tools, then release all resources."""
    async with MultiServerMCPClient() as client:
        return await client.discover_all_tools()
