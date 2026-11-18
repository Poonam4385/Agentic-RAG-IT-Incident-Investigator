"""Convert discovered MCP tools into asynchronous LangChain tools."""

import asyncio
import json
import re
from typing import Any, Literal, Union

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from app.mcp_client.multi_server_client import (
    MultiServerMCPClient,
    _known_secrets,
    _safe_error,
)


class LangChainAdapterError(RuntimeError):
    """Raised when an MCP tool cannot be represented safely as a LangChain tool."""


def _safe_value(value: Any) -> Any:
    secrets = _known_secrets()
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_safe_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _safe_value(item) for key, item in value.items()}
    return value


def _safe_schema_name(name: str) -> str:
    safe_name = re.sub(r"\W|^(?=\d)", "_", name)
    return safe_name or "MCPArguments"


def _annotation_from_schema(
    schema: dict[str, Any], model_name: str
) -> Any:
    if "anyOf" in schema or "oneOf" in schema:
        variants = schema.get("anyOf", schema.get("oneOf", []))
        annotations = [
            _annotation_from_schema(variant, model_name)
            for variant in variants
            if isinstance(variant, dict)
        ]
        if not annotations:
            return Any
        return Union[tuple(annotations)]

    if "const" in schema:
        return Literal[schema["const"]]
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return Literal[tuple(schema["enum"])]

    field_type = schema.get("type")
    if isinstance(field_type, list):
        variants = [{"type": item} for item in field_type]
        return Union[
            tuple(_annotation_from_schema(item, model_name) for item in variants)
        ]
    if field_type == "array":
        item_schema = schema.get("items", {})
        item_type = (
            _annotation_from_schema(item_schema, f"{model_name}Item")
            if isinstance(item_schema, dict)
            else Any
        )
        return list[item_type]
    if field_type == "object" or "properties" in schema:
        return _model_from_schema(schema, model_name)
    return {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "null": type(None),
    }.get(field_type, Any)


def _field_options(schema: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if isinstance(schema.get("description"), str):
        options["description"] = schema["description"]
    if "title" in schema:
        options["title"] = schema["title"]
    for source, target in (
        ("minimum", "ge"),
        ("maximum", "le"),
        ("exclusiveMinimum", "gt"),
        ("exclusiveMaximum", "lt"),
        ("minLength", "min_length"),
        ("maxLength", "max_length"),
        ("pattern", "pattern"),
        ("minItems", "min_length"),
        ("maxItems", "max_length"),
    ):
        if source in schema:
            options[target] = schema[source]
    return options


def _model_from_schema(
    schema: dict[str, Any], model_name: str
) -> type[BaseModel]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise LangChainAdapterError("MCP tool input schema has invalid properties.")
    required = set(schema.get("required", []))
    fields: dict[str, tuple[Any, Any]] = {}
    for field_name, field_schema in properties.items():
        if not isinstance(field_name, str) or not isinstance(field_schema, dict):
            raise LangChainAdapterError("MCP tool input schema contains an invalid field.")
        annotation = _annotation_from_schema(
            field_schema, f"{model_name}_{field_name}"
        )
        if field_name in required:
            default = ...
        else:
            default = field_schema.get("default", None)
        fields[field_name] = (
            annotation,
            Field(default=default, **_field_options(field_schema)),
        )

    return create_model(
        _safe_schema_name(model_name),
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _argument_model(tool_definition: dict[str, Any]) -> type[BaseModel]:
    schema = tool_definition.get("input_schema")
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise LangChainAdapterError(
            f"Tool '{tool_definition.get('qualified_name', 'unknown')}' "
            "does not have an object input schema."
        )
    return _model_from_schema(
        schema, f"{tool_definition['qualified_name']}Arguments"
    )


class LangChainMCPAdapter:
    """Build LangChain tools that invoke the given MCP client's active sessions."""

    def __init__(self, client: MultiServerMCPClient) -> None:
        self.client = client
        self.tool_registry: dict[str, dict[str, Any]] = {}
        self.langchain_tools: list[StructuredTool] = []
        self._discovery_lock = asyncio.Lock()
        self._tools_discovered = False

    async def get_langchain_tools(self) -> list[StructuredTool]:
        """Refresh MCP discovery and convert tools into server-qualified tools."""
        async with self._discovery_lock:
            tools = await self._discover_langchain_tools()
            self._tools_discovered = True
            return tools

    async def ensure_langchain_tools(self) -> list[StructuredTool]:
        """Discover once for callers that share the adapter across parallel nodes."""
        async with self._discovery_lock:
            if self._tools_discovered:
                return list(self.langchain_tools)
            tools = await self._discover_langchain_tools()
            self._tools_discovered = True
            return tools

    async def _discover_langchain_tools(self) -> list[StructuredTool]:
        discovered = await self.client.discover_all_tools()
        converted: list[StructuredTool] = []
        registry: dict[str, dict[str, Any]] = {}

        for discovered_name, definition in discovered.items():
            server_name = definition.get("server")
            original_name = definition.get("name")
            if not isinstance(server_name, str) or not isinstance(original_name, str):
                raise LangChainAdapterError(
                    f"Discovered MCP tool '{discovered_name}' has invalid routing metadata."
                )
            qualified_name = f"{server_name}__{original_name}"
            if qualified_name in registry:
                raise LangChainAdapterError(
                    f"Duplicate server-qualified MCP tool name: {qualified_name}."
                )
            definition = {
                **definition,
                "qualified_name": qualified_name,
            }
            args_schema = _argument_model(definition)
            description = definition.get("description") or (
                f"MCP tool {original_name} from server {server_name}."
            )

            async def invoke_tool(
                _server: str = server_name,
                _original: str = original_name,
                _schema: type[BaseModel] = args_schema,
                **kwargs: Any,
            ) -> dict[str, Any]:
                try:
                    validated = _schema.model_validate(kwargs)
                except ValidationError as exc:
                    raise ToolException(
                        f"Invalid arguments for '{_server}__{_original}': "
                        f"{_safe_error(exc)}"
                    ) from exc

                arguments = validated.model_dump(exclude_unset=True)
                try:
                    result = await self.client.call_tool(
                        _server, _original, arguments
                    )
                except Exception as exc:
                    raise ToolException(
                        f"Execution failed for '{_server}__{_original}': "
                        f"{_safe_error(exc)}"
                    ) from exc

                if result.get("is_error"):
                    error_content = _safe_value(result.get("content", []))
                    raise ToolException(
                        f"MCP tool '{_server}__{_original}' returned an error: "
                        f"{json.dumps(error_content, default=str)}"
                    )
                return _safe_value(result)

            tool = StructuredTool.from_function(
                coroutine=invoke_tool,
                name=qualified_name,
                description=description,
                args_schema=args_schema,
                infer_schema=False,
                metadata={
                    "server": server_name,
                    "mcp_tool_name": original_name,
                    "mcp_input_schema": definition.get("input_schema", {}),
                },
            )
            converted.append(tool)
            registry[qualified_name] = definition

        self.tool_registry = registry
        self.langchain_tools = converted
        return list(converted).copy()


async def get_langchain_tools(
    client: MultiServerMCPClient,
) -> list[StructuredTool]:
    """Discover tools from an active multi-server client as LangChain tools."""
    adapter = LangChainMCPAdapter(client)
    return await adapter.get_langchain_tools()
