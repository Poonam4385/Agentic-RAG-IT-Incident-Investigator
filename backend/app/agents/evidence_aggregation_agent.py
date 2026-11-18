"""Merge specialist outputs into one source-attributed evidence collection."""

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from app.agents._specialist_utils import execution_metadata
from app.schemas import AgentObservation, Evidence


_EVIDENCE_FIELDS = (
    "historical_evidence",
    "log_evidence",
    "metrics_evidence",
    "prometheus_evidence",
    "grafana_evidence",
)


class EvidenceAggregationAgent:
    """Validate, classify, and deduplicate evidence without merging its sources."""

    name = "evidence_aggregation"

    def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        expected_sources = {
            "historical_evidence": ("historical_rag", "historical"),
            "log_evidence": ("application_logs", "current"),
            "metrics_evidence": ("service_metrics", "current"),
            "prometheus_evidence": ("prometheus", "current"),
            "grafana_evidence": ("grafana", "current"),
        }
        by_id: dict[str, Evidence] = {}
        errors: list[str] = []
        for field in _EVIDENCE_FIELDS:
            expected_source, expected_classification = expected_sources[field]
            for value in state.get(field, []):
                try:
                    item = (
                        value
                        if isinstance(value, Evidence)
                        else Evidence.model_validate(value)
                    )
                    if (
                        item.source_type != expected_source
                        or item.evidence_classification != expected_classification
                    ):
                        raise ValueError(
                            f"Evidence in {field} has inconsistent source attribution."
                        )
                except (ValidationError, TypeError, ValueError) as exc:
                    errors.append(
                        f"Skipped invalid {field} item ({exc.__class__.__name__})."
                    )
                    continue
                by_id[item.evidence_id] = item

        observations_by_id: dict[str, AgentObservation] = {}
        for observation_list in (
            state.get("rag_observations", []),
            state.get("observations", []),
        ):
            for item in observation_list:
                try:
                    observation_item = (
                        item
                        if isinstance(item, AgentObservation)
                        else AgentObservation.model_validate(item)
                    )
                except (ValidationError, TypeError, ValueError) as exc:
                    errors.append(
                        "Skipped invalid observation "
                        f"({exc.__class__.__name__})."
                    )
                    continue
                observations_by_id[observation_item.observation_id] = observation_item

        items = list(by_id.values())
        warnings = []
        if not items:
            warnings.append("Evidence aggregation completed with no valid evidence.")
        branch_statuses = [
            metadata.get("status")
            for name, metadata in state.get("execution_metadata", {}).items()
            if name in {
                "historical_rag",
                "log_analysis",
                "metrics_analysis",
                "prometheus_analysis",
                "grafana_analysis",
            }
        ]
        failed_branches = sum(status == "failed" for status in branch_statuses)
        successful_branches = sum(status == "completed" for status in branch_statuses)
        no_evidence_branches = sum(
            status == "no_evidence" for status in branch_statuses
        )
        if not items and failed_branches == len(branch_statuses) and branch_statuses:
            status = "failed"
        elif not items and no_evidence_branches == len(branch_statuses) and branch_statuses:
            status = "no_evidence"
        elif items and failed_branches:
            status = "partial_success"
        elif items:
            status = "success"
        elif failed_branches and (successful_branches or no_evidence_branches):
            status = "partial_success"
        else:
            status = "no_evidence"

        aggregation_metadata = execution_metadata(
            status="completed" if items else "no_evidence",
            started_at=started_at,
            evidence_count=len(items),
            error="; ".join(errors) if errors else None,
        )
        return {
            "consolidated_evidence": items,
            "observations": list(observations_by_id.values()),
            "evidence_gaps": list(state.get("evidence_gaps", [])),
            "root_cause_findings": list(state.get("root_cause_findings", [])),
            "recommendations": list(state.get("recommendations", [])),
            "errors": [*state.get("errors", []), *errors],
            "warnings": [*state.get("warnings", []), *warnings],
            "current_stage": "evidence_aggregated",
            "investigation_status": status,
            "execution_metadata": {
                self.name: aggregation_metadata,
                "workflow": {"status": status},
            },
        }
