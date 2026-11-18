"""Demonstrate dynamic MCP-to-LangChain tool conversion and invocation."""

import asyncio
import json
from typing import Any

from app.mcp_client.multi_server_client import MultiServerMCPClient
from app.mcp_client.langchain_adapter import LangChainMCPAdapter


def _default_arguments(schema: dict[str, Any]) -> dict[str, Any]:
    arguments = {}
    properties = schema.get("properties", {})
    for name in schema.get("required", []):
        field = properties[name]
        field_type = field.get("type")
        arguments[name] = {
            "string": "sample",
            "integer": 1,
            "number": 1.0,
            "boolean": True,
        }.get(field_type)
    for name, field in properties.items():
        if name not in arguments and "default" in field:
            arguments[name] = field["default"]
    return arguments


async def main() -> None:
    async with MultiServerMCPClient() as client:
        await client.connect_all()
        adapter = LangChainMCPAdapter(client)
        tools = await adapter.get_langchain_tools()

        print("Discovered LangChain tools:")
        for tool in tools:
            print(
                json.dumps(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "server": tool.metadata.get("server"),
                        "arguments": tool.args_schema.model_json_schema(),
                    },
                    indent=2,
                )
            )

        log_tool = next(
            (
                tool
                for tool in tools
                if tool.metadata.get("server") == "log"
                and all(
                    not field.is_required()
                    for field in tool.args_schema.model_fields.values()
                )
            ),
            None,
        )
        if log_tool is None:
            raise RuntimeError("No optional-argument read-only Log MCP tool was discovered.")

        arguments = _default_arguments(log_tool.args_schema.model_json_schema())
        if "limit" in log_tool.args_schema.model_fields:
            arguments["limit"] = 3
        result = await log_tool.ainvoke(arguments)
        print(f"\nActual result from {log_tool.name}:")
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
