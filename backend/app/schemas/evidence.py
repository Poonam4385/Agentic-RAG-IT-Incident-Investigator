"""Structured evidence with explicit historical/current classification."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


EvidenceSourceType = Literal[
    "historical_rag",
    "application_logs",
    "service_metrics",
    "prometheus",
    "grafana",
]
EvidenceClassification = Literal["historical", "current"]


class Evidence(BaseModel):
    """A sourced observation; historical incidents are never current evidence."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1)
    source_type: EvidenceSourceType
    source_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    observed_at: datetime | None = None
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None
    service: str | None = None
    severity: str | None = None
    raw_reference: str | dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    evidence_classification: EvidenceClassification | None = None

    @model_validator(mode="after")
    def classify_and_validate_evidence(self) -> "Evidence":
        expected = (
            "historical" if self.source_type == "historical_rag" else "current"
        )
        if self.evidence_classification is None:
            self.evidence_classification = expected
        elif self.evidence_classification != expected:
            raise ValueError(
                f"{self.source_type} evidence must be classified as {expected}."
            )
        if self.time_range_start is not None and self.time_range_end is not None:
            try:
                is_invalid_range = self.time_range_end < self.time_range_start
            except TypeError as exc:
                raise ValueError(
                    "Evidence range timestamps must use compatible timezone information."
                ) from exc
            if is_invalid_range:
                raise ValueError("time_range_end must be at or after time_range_start.")
        return self
