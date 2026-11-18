"""Supervisor for deciding when investigation evidence is ready for RCA."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.schemas.supervisor import SupervisorDecision


class SupervisorAgent:
    """Simple deterministic supervisor that gates RCA by evidence quality."""

    name = "supervisor"

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        evidence = []
        for key in ("log_evidence", "metrics_evidence", "prometheus_evidence", "grafana_evidence"):
            evidence.extend(state.get(key, []) or [])
        evidence_ids = sorted({item.evidence_id for item in evidence if getattr(item, "evidence_id", None)})

        if not evidence_ids:
            decision = SupervisorDecision(
                status="no_evidence",
                summary="No current operational evidence was gathered.",
                evidence_ids=[],
                reasons=["No log, metrics, Prometheus, or Grafana evidence was available."],
                requires_rca=False,
            )
            return {"supervisor_decision": decision, "investigation_status": "no_evidence"}

        observations = state.get("observations") or []
        conflict_reasons = [
            str(item)
            for item in (state.get("errors") or [])
            if "conflict" in str(item).lower() or "contradict" in str(item).lower()
        ]
        if observations and any(
            "contradict" in str(item.description).lower() for item in observations
        ):
            conflict_reasons.append("Observation descriptions indicate conflicting evidence.")

        if conflict_reasons:
            decision = SupervisorDecision(
                status="conflicting_evidence",
                summary="Evidence is conflicting or contains unresolved contradictions.",
                evidence_ids=evidence_ids,
                reasons=conflict_reasons,
                requires_rca=False,
            )
            return {"supervisor_decision": decision, "investigation_status": "partial"}

        if len(evidence_ids) < 2:
            decision = SupervisorDecision(
                status="needs_more_evidence",
                summary="The investigation has evidence but not enough to support a stable RCA.",
                evidence_ids=evidence_ids,
                reasons=["Current operational evidence is still too sparse for RCA."],
                requires_rca=False,
            )
            return {"supervisor_decision": decision, "investigation_status": "partial"}

        decision = SupervisorDecision(
            status="ready_for_rca",
            summary="Sufficient evidence was collected from multiple operational sources.",
            evidence_ids=evidence_ids,
            reasons=["At least two independent current evidence sources are available."],
            requires_rca=True,
        )
        return {"supervisor_decision": decision, "investigation_status": "in_progress"}


__all__ = ["SupervisorAgent"]
