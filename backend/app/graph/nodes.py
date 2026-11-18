"""Independent specialist node functions; no graph edges or workflow are defined."""

from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agents.evidence_aggregation_agent import EvidenceAggregationAgent
from app.agents.grafana_analysis_agent import GrafanaAnalysisAgent
from app.agents.historical_rag_agent import HistoricalRAGAgent
from app.agents.log_analysis_agent import LogAnalysisAgent
from app.agents.metrics_analysis_agent import MetricsAnalysisAgent
from app.agents.prometheus_analysis_agent import PrometheusAnalysisAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.report_generation_agent import ReportGenerationAgent
from app.agents.root_cause_agent import RootCauseAnalysisAgent
from app.agents.supervisor_agent import SupervisorAgent
from app.graph.state import InvestigationState
from app.mcp_client.langchain_adapter import LangChainMCPAdapter
from app.schemas.investigation_report import (
    InvestigationReport,
    ReportConclusion,
)
from app.schemas.recommendations import RecommendationResult


def _configurable(config: RunnableConfig | None) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    configurable = config.get("configurable", {})
    return configurable if isinstance(configurable, Mapping) else {}


def _resolve_agent(
    agent_key: str, config: RunnableConfig | None
) -> Any:
    configurable = _configurable(config)
    configured_agents = configurable.get("specialist_agents", {})
    if isinstance(configured_agents, Mapping):
        configured = configured_agents.get(agent_key)
        if configured is not None:
            return configured

    adapter = configurable.get("mcp_adapter")
    if agent_key == "historical_rag":
        return HistoricalRAGAgent()
    agent_type = {
        "log_analysis": LogAnalysisAgent,
        "metrics_analysis": MetricsAnalysisAgent,
        "prometheus_analysis": PrometheusAnalysisAgent,
        "grafana_analysis": GrafanaAnalysisAgent,
    }[agent_key]
    return agent_type(
        adapter if isinstance(adapter, LangChainMCPAdapter) else None
    )


async def historical_rag_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run historical retrieval as an independent LangGraph-compatible node."""
    agent = _resolve_agent("historical_rag", config)
    return await agent.run(state)


async def log_analysis_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run read-only application log analysis."""
    agent = _resolve_agent("log_analysis", config)
    return await agent.run(state)


async def metrics_analysis_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run read-only service metrics analysis."""
    agent = _resolve_agent("metrics_analysis", config)
    return await agent.run(state)


async def prometheus_analysis_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run read-only Prometheus analysis."""
    agent = _resolve_agent("prometheus_analysis", config)
    return await agent.run(state)


async def grafana_analysis_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run read-only Grafana analysis."""
    agent = _resolve_agent("grafana_analysis", config)
    return await agent.run(state)


def evidence_aggregation_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Aggregate branch evidence while preserving source classification."""
    del config
    return EvidenceAggregationAgent().run(state)


async def supervisor_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Gate whether the investigation has enough evidence to proceed to RCA."""
    del config
    return await SupervisorAgent().run(state)


async def root_cause_analysis_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Run the evidence-grounded RCA flow after the supervisor approves it."""
    del config
    return await RootCauseAnalysisAgent().run(state)


async def recommendation_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Generate advisory recommendations only from a supported RCA result."""
    configurable = _configurable(config)
    agent = configurable.get("recommendation_agent")
    if agent is None:
        agent = RecommendationAgent()
    try:
        return await agent.run(state)
    except Exception as exc:
        return {
            "recommendation_result": RecommendationResult(
                status="failed",
                incident_id=state.get("incident_id"),
                overall_summary=(
                    "Recommendation generation failed safely; no actions were proposed."
                ),
                evidence_gaps=[],
            ),
            "errors": [
                f"Recommendation node failed unexpectedly ({exc.__class__.__name__})."
            ],
            "warnings": ["Recommendation generation produced no actions."],
        }


async def report_generation_node(
    state: InvestigationState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    """Build a full or partial report after the investigation branches finish."""
    configurable = _configurable(config)
    agent = configurable.get("report_generation_agent")
    if agent is None:
        agent = ReportGenerationAgent()
    try:
        return await agent.run(state)
    except Exception as exc:
        report = InvestigationReport(
            incident_id=state.get("incident_id"),
            incident_summary=state.get("incident_description")
            or "Incident description was not provided.",
            affected_service=state.get("affected_service"),
            investigation_status="failed",
            report_status="failed",
            conclusion=ReportConclusion(
                outcome="Report generation failed; no conclusions were added.",
                root_cause_established=False,
                remaining_uncertainty=["A structured report could not be assembled."],
            ),
            limitations=["Report generation failed before source data was summarized."],
        )
        return {
            "investigation_report": report,
            "final_report": report,
            "errors": [
                f"Report generation node failed ({exc.__class__.__name__})."
            ],
            "warnings": ["No investigation conclusions were fabricated."],
            "current_stage": "report_generation_failed",
            "investigation_status": "failed",
            "execution_metadata": {
                "report_generation": {
                    "status": "failed",
                    "evidence_count": 0,
                    "finding_count": 0,
                    "recommendation_count": 0,
                }
            },
        }


SPECIALIST_NODE_FUNCTIONS = {
    "historical_rag": historical_rag_node,
    "log_analysis": log_analysis_node,
    "metrics_analysis": metrics_analysis_node,
    "prometheus_analysis": prometheus_analysis_node,
    "grafana_analysis": grafana_analysis_node,
    "evidence_aggregation": evidence_aggregation_node,
}
