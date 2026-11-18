"""HTTP response schemas built from the existing investigation models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.incident import IncidentRequest
from app.schemas.investigation_report import InvestigationReport
from app.schemas.supervisor import SupervisorDecision

ReportStatus = Literal["completed", "partial", "insufficient_evidence", "failed"]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    application: str
    api_version: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"]
    application: str
    checks: dict[str, Literal["ready"]]


class InvestigationResponse(BaseModel):
    """Correlation and request context plus the complete structured report."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: str = Field(min_length=1)
    status: ReportStatus
    incident_metadata: IncidentRequest
    supervisor_decision: SupervisorDecision | None = None
    report: InvestigationReport
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def report_fields_are_consistent(self) -> "InvestigationResponse":
        if self.status != self.report.report_status:
            raise ValueError("status must match the report status.")
        if self.warnings != self.report.warnings:
            raise ValueError("warnings must match the report warnings.")
        if self.limitations != self.report.limitations:
            raise ValueError("limitations must match the report limitations.")
        return self
