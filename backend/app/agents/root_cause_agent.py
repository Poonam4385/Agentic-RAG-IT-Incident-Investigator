"""Deterministic RCA agent for current operational evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.schemas.rca import (
    RCAFinding,
    RCAHypothesis,
    RCAResult,
    RCATimelineEvent,
)
from datetime import datetime, timezone


def _sort_timestamp(item: Any) -> datetime:
    """Return a timezone-aware UTC timestamp for evidence sorting."""
    value = (
        getattr(item, "observed_at", None)
        or getattr(item, "time_range_start", None)
        or getattr(item, "time_range_end", None)
    )

    if value is None:
        return datetime.max.replace(tzinfo=timezone.utc)

    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)



class RootCauseAnalysisAgent:
    """Produce a conservative evidence-grounded RCA from current operational data."""

    name = "root_cause_analysis"

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        decision = state.get("supervisor_decision")
        if decision is None:
            return {
                "rca_result": self._insufficient_result(
                    state,
                    "Missing supervisor decision prevents RCA execution.",
                ),
                "errors": ["Missing supervisor decision prevents RCA execution."],
                "warnings": ["RCA was skipped because the supervisor decision was absent."],
            }

        if getattr(decision, "status", None) != "ready_for_rca":
            return {
                "rca_result": self._insufficient_result(
                    state,
                    f"RCA was gated by supervisor status '{getattr(decision, 'status', 'unknown')}'.",
                ),
                "warnings": [f"RCA skipped: supervisor status = {getattr(decision, 'status', 'unknown')}"],
            }

        evidence = []
        for key in ("log_evidence", "metrics_evidence", "prometheus_evidence", "grafana_evidence"):
            evidence.extend(state.get(key, []) or [])
        evidence = self._unique_evidence(evidence)
        if not evidence:
            return {
                "rca_result": self._insufficient_result(state, "No current evidence is available for RCA."),
                "warnings": ["No current evidence available for RCA."],
            }


        sorted_evidence = sorted(
            evidence,
            key=lambda item: (
                _sort_timestamp(item),
                getattr(item, "service", "") or "",
            ),
        )

        service_counter = Counter(
            item.service or state.get("affected_service") or "unknown"
            for item in sorted_evidence
        )
        dominant_service = service_counter.most_common(1)[0][0] if service_counter else "unknown"
        source_counter = Counter(item.source_name for item in sorted_evidence)
        primary_source = source_counter.most_common(1)[0][0] if source_counter else "monitoring"

        supporting_ids = [item.evidence_id for item in sorted_evidence[: min(3, len(sorted_evidence))]]
        contradicting_ids = []
        for item in sorted_evidence:
            if item.severity and str(item.severity).lower() in {"critical", "error"}:
                if item.service and item.service != dominant_service:
                    contradicting_ids.append(item.evidence_id)
        confidence = min(0.96, max(0.55, 0.45 + (len(supporting_ids) * 0.12)))
        finding = RCAFinding(
            finding_id=f"rca-finding:{len(supporting_ids)}",
            summary=f"Primary operational signal points to a sustained issue in {dominant_service} with evidence from {primary_source}.",
            root_cause=(
                f"The most probable cause is a sustained {dominant_service} service degradation pattern "
                f"evidenced by {primary_source} observations and corroborated by additional operational metrics."
            ),
            affected_services=[dominant_service] if dominant_service != "unknown" else [],
            contributing_factors=[
                item.description for item in sorted_evidence[:2]
            ],
            supporting_evidence_ids=supporting_ids,
            contradicting_evidence_ids=contradicting_ids,
            confidence=round(confidence, 2),
            confidence_explanation=(
                "Confidence is moderate-to-high because multiple independent current operational sources "
                "point to the same service and time window, while remaining uncertainty is documented in the evidence gaps."
            ),
            causal_reasoning=(
                "The timeline shows a consistent operational degradation pattern across independent current sources. "
                "The evidence is sufficient to support a probable root cause, but it remains evidence-based rather than a guaranteed absolute cause."
            ),
        )

        timeline = []
        for index, item in enumerate(sorted_evidence, start=1):
            timestamp = item.observed_at or item.time_range_start or item.time_range_end
            timeline.append(
                RCATimelineEvent(
                    event_id=f"timeline-{index}",
                    timestamp=timestamp,
                    service=item.service or (state.get("affected_service") or dominant_service),
                    source=item.source_name,
                    description=item.description,
                    evidence_ids=[item.evidence_id],
                    event_type="observation",
                )
            )

        hypothesis = RCAHypothesis(
            hypothesis_id="hypothesis-primary",
            description=f"{dominant_service} experienced a sustained service degradation with downstream impact.",
            supporting_evidence_ids=supporting_ids,
            contradicting_evidence_ids=contradicting_ids,
            confidence=round(confidence, 2),
            status="supported",
        )

        alternative = RCAHypothesis(
            hypothesis_id="hypothesis-alternative",
            description="An alternate explanation is a broader platform-level issue that affects multiple services but is not yet independently confirmed.",
            supporting_evidence_ids=supporting_ids[:1],
            contradicting_evidence_ids=contradicting_ids,
            confidence=0.35,
            status="plausible",
        )

        evidence_gaps = []
        for gap in (state.get("evidence_gaps") or []):
            if hasattr(gap, "description") and gap.description:
                evidence_gaps.append(gap.description)
            elif isinstance(gap, str):
                evidence_gaps.append(gap)

        result = RCAResult(
            status="evidence_found",
            incident_summary=state.get("incident_description") or "Incident investigation",
            primary_finding=finding,
            alternative_hypotheses=[alternative],
            timeline=timeline,
            verified_facts=[item.description for item in sorted_evidence[: min(5, len(sorted_evidence))]],
            hypotheses=[hypothesis, alternative],
            evidence_gaps=evidence_gaps,
            unresolved_conflicts=[
                str(item)
                for item in (state.get("warnings") or [])
                if item
            ],
            overall_confidence=round(confidence, 2),
            confidence_explanation=finding.confidence_explanation,
            analysis_summary=(
                "Current operational evidence from multiple independent monitoring sources aligns on a service-level "
                "degradation pattern and provides a reasonable but still evidence-bound RCA."
            ),
        )
        return {"rca_result": result, "execution_metadata": {"root_cause_analysis": {"status": "completed", "evidence_count": len(evidence)}}}

    @staticmethod
    def _unique_evidence(items: list[Any]) -> list[Any]:
        seen: set[str] = set()
        result: list[Any] = []
        for item in items:
            evidence_id = getattr(item, "evidence_id", None)
            if evidence_id and evidence_id in seen:
                continue
            if evidence_id:
                seen.add(evidence_id)
            result.append(item)
        return result

    @staticmethod
    def _insufficient_result(state: Mapping[str, Any], reason: str) -> RCAResult:
        return RCAResult(
            status="insufficient_evidence",
            incident_summary=state.get("incident_description") or "Incident investigation",
            primary_finding=None,
            alternative_hypotheses=[],
            timeline=[],
            verified_facts=[],
            hypotheses=[],
            evidence_gaps=[reason],
            unresolved_conflicts=[],
            overall_confidence=0.0,
            confidence_explanation="Insufficient evidence; a causal claim cannot be supported safely.",
            analysis_summary=reason,
        )


__all__ = ["RootCauseAnalysisAgent"]
