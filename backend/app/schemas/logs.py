"""Structured response models for querying local application logs."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LogRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    timestamp: datetime
    level: str
    service: str
    message: str
    source: str
    raw: dict[str, Any]


class LogQueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    logs: list[LogRecord] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    services: list[str] = Field(default_factory=list)
