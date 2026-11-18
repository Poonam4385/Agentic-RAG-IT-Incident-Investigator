"""Specialist investigation agents with shared client dependency wiring."""

from collections.abc import Mapping
from typing import Any, Protocol

from app.agents.grafana_analysis_agent import GrafanaAnalysisAgent
from app.agents.historical_rag_agent import HistoricalRAGAgent
from app.agents.log_analysis_agent import LogAnalysisAgent
from app.agents.metrics_analysis_agent import MetricsAnalysisAgent
from app.agents.prometheus_analysis_agent import PrometheusAnalysisAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.report_generation_agent import ReportGenerationAgent
from app.agents.root_cause_agent import RootCauseAnalysisAgent
from app.agents.supervisor_agent import SupervisorAgent
from app.mcp_client.langchain_adapter import LangChainMCPAdapter


class SpecialistAgent(Protocol):
    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]: ...


def create_specialist_agents(
    adapter: LangChainMCPAdapter,
) -> dict[str, SpecialistAgent]:
    """Create five specialists sharing one MCP client/adapter and its sessions."""
    return {
        "historical_rag": HistoricalRAGAgent(),
        "log_analysis": LogAnalysisAgent(adapter),
        "metrics_analysis": MetricsAnalysisAgent(adapter),
        "prometheus_analysis": PrometheusAnalysisAgent(adapter),
        "grafana_analysis": GrafanaAnalysisAgent(adapter),
    }


__all__ = [
    "GrafanaAnalysisAgent",
    "HistoricalRAGAgent",
    "LogAnalysisAgent",
    "MetricsAnalysisAgent",
    "PrometheusAnalysisAgent",
    "RecommendationAgent",
    "ReportGenerationAgent",
    "RootCauseAnalysisAgent",
    "SpecialistAgent",
    "SupervisorAgent",
    "create_specialist_agents",
]