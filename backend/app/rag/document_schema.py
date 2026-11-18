"""Backward-compatible document export for historical incident records."""

from langchain_core.documents import Document

IncidentDocument = Document

__all__ = ["Document", "IncidentDocument"]
