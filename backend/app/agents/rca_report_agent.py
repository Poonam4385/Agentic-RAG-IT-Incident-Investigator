"""Compatibility wrapper for the RCA agent. This module preserves the legacy name while reusing the canonical implementation."""

from app.agents.root_cause_agent import RootCauseAnalysisAgent

RCAReportAgent = RootCauseAnalysisAgent

__all__ = ["RCAReportAgent", "RootCauseAnalysisAgent"]
