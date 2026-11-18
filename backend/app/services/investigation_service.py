
"""HTTP-independent service for invoking the existing LangGraph workflow."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from app.schemas.api import InvestigationResponse
from app.schemas.incident import IncidentRequest
from app.schemas.investigation_report import InvestigationReport
from app.schemas.supervisor import SupervisorDecision

from app.mcp_client.multi_server_client import MultiServerMCPClient
from app.mcp_client.langchain_adapter import LangChainMCPAdapter


WorkflowRunner = Callable[..., Awaitable[Mapping[str, Any]]]


class InvestigationServiceError(Exception):
    """Safe, client-facing failure from the investigation service."""

    code = "investigation_failed"
    public_message = "The investigation could not be completed."


class InvestigationWorkflowError(InvestigationServiceError):
    code = "workflow_failed"
    public_message = "The investigation workflow failed."


class InvestigationReportMissingError(InvestigationServiceError):
    code = "report_missing"
    public_message = "The investigation completed without a report."


class InvalidInvestigationResultError(InvestigationServiceError):
    code = "invalid_investigation_result"
    public_message = "The investigation returned an invalid result."


class InvestigationService:
    """Execute the existing async workflow and validate its final report."""

    def __init__(
        self,
        workflow_runner: WorkflowRunner | None = None,
    ) -> None:
        self._workflow_runner = workflow_runner

    async def investigate(
        self,
        incident: IncidentRequest,
        *,
        investigation_id: str,
    ) -> InvestigationResponse:

        validated_request = IncidentRequest.model_validate(incident)
        runner = self._workflow_runner or self._load_workflow_runner()

        workflow_config = {
            "configurable": {
                "thread_id": investigation_id,
            },
            "metadata": {
                "correlation_id": investigation_id,
            },
        }

        try:
            if self._workflow_runner is not None:
                # Preserve dependency injection for existing unit tests.
                state = await runner(
                    validated_request.model_copy(deep=True),
                    config=workflow_config,
                    include_rca=True,
                )

            else:
                # Connect to existing MCP servers.
                async with MultiServerMCPClient() as client:

                    await client.connect_all()

                    # Create the shared LangChain MCP adapter.
                    adapter = LangChainMCPAdapter(client)

                    # Discover tools from connected MCP servers.
                    await adapter.ensure_langchain_tools()

                    # Supply adapter to LangGraph specialist agents.
                    workflow_config["configurable"]["mcp_adapter"] = adapter

                    # Keep MCP sessions active during investigation.
                    state = await runner(
                        validated_request.model_copy(deep=True),
                        config=workflow_config,
                        include_rca=True,
                    )

        except Exception:
            raise InvestigationWorkflowError() from None

        if not isinstance(state, Mapping):
            raise InvalidInvestigationResultError() from None

        report_data = state.get("investigation_report")

        if report_data is None:
            report_data = state.get("final_report")

        if report_data is None:
            raise InvestigationReportMissingError() from None

        try:
            if isinstance(report_data, InvestigationReport):
                report_data = report_data.model_dump(mode="python")

            report = InvestigationReport.model_validate(report_data)

            decision_data = state.get("supervisor_decision")

            if decision_data is not None:
                if isinstance(decision_data, SupervisorDecision):
                    decision_data = decision_data.model_dump(mode="python")

                decision = SupervisorDecision.model_validate(
                    decision_data
                )
            else:
                decision = None

            return InvestigationResponse(
                investigation_id=investigation_id,
                status=report.report_status,
                incident_metadata=validated_request.model_copy(
                    deep=True
                ),
                supervisor_decision=decision,
                report=report,
                warnings=list(report.warnings),
                limitations=list(report.limitations),
            )

        except (TypeError, ValueError):
            raise InvalidInvestigationResultError() from None

    @staticmethod
    def _load_workflow_runner() -> WorkflowRunner:
        from app.graph.workflow import run_investigation

        return run_investigation
