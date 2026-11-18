"""Local stdio configuration for the project's MCP servers."""

import sys
from dataclasses import dataclass
from pathlib import Path

from mcp import StdioServerParameters


BACKEND_DIRECTORY = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuration needed to launch one local MCP server."""

    name: str
    module: str

    def parameters(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", self.module],
            cwd=BACKEND_DIRECTORY,
        )


SERVER_CONFIGS = {
    "log": MCPServerConfig("log", "app.mcp_servers.log_mcp_server"),
    "metrics": MCPServerConfig("metrics", "app.mcp_servers.metrics_mcp_server"),
    "prometheus": MCPServerConfig(
        "prometheus", "app.mcp_servers.prometheus_mcp_server"
    ),
    "grafana": MCPServerConfig("grafana", "app.mcp_servers.grafana_mcp_server"),
}
