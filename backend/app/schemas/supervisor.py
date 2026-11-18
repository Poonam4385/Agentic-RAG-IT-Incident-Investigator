"""Supervisor decision schema for investigation flow control."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SupervisorDecisionStatus = Literal[
    "ready_for_rca",
    "needs_more_evidence",
    "conflicting_evidence",
    "no_evidence",
]


class SupervisorDecision(BaseModel):
    """Decision produced after evidence aggregation about whether RCA should run."""

    model_config = ConfigDict(extra="forbid")

    status: SupervisorDecisionStatus
    summary: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    requires_rca: bool = False
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


__all__ = ["SupervisorDecision", "SupervisorDecisionStatus"]
