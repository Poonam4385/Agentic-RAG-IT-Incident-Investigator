"""Input schema for an incident investigation request."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class IncidentRequest(BaseModel):
    """User-provided incident description and optional investigation context."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str | None = None
    description: str = Field(min_length=1)
    affected_service: str | None = None
    environment: str | None = None
    severity: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    additional_context: dict[str, Any] | None = None

    @field_validator(
        "incident_id", "description", "affected_service", "environment", "severity"
    )
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip()

    @field_validator("description")
    @classmethod
    def description_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must not be empty.")
        return value.strip()

    @model_validator(mode="after")
    def end_must_not_precede_start(self) -> "IncidentRequest":
        if self.start_time is not None and self.end_time is not None:
            try:
                is_invalid_range = self.end_time < self.start_time
            except TypeError as exc:
                raise ValueError(
                    "start_time and end_time must use compatible timezone information."
                ) from exc
            if is_invalid_range:
                raise ValueError("end_time must be at or after start_time.")
        return self
