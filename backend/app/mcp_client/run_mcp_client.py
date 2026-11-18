"""Example: connect to MCP servers, discover tools, and call a safe log tool."""

import asyncio
import json

from app.mcp_client.multi_server_client import MultiServerMCPClient


async def main() -> None:
    async with MultiServerMCPClient() as client:
        statuses = await client.connect_all()
        print("MCP server connections:")
        for server_name, status in statuses.items():
            print(
                f"  {server_name}: "
                f"{'connected' if status['connected'] else 'unavailable'}"
            )
            if status["error"] and status["error"] != "Not connected.":
                print(f"    {status['error']}")

        tools = await client.discover_all_tools()
        print("\nDiscovered MCP tools:")
        for server_name in client.server_configs:
            server_tools = [
                name for name, details in tools.items()
                if details["server"] == server_name
            ]
            print(f"  {server_name}: {', '.join(server_tools) or '(none)'}")

        if "log" in client.sessions and "log__get_recent_logs" in tools:
            result = await client.call_unified_tool(
                "log__get_recent_logs", {"limit": 3}
            )
            print("\nSample read-only log tool result:")
            print(json.dumps(result, indent=2, default=str))
        else:
            print("\nSample log tool skipped: Log MCP server is unavailable.")


if __name__ == "__main__":
    asyncio.run(main())
