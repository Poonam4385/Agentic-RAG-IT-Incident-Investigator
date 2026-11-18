"""Application settings sourced from the process environment."""

from __future__ import annotations

import os

APP_NAME = "Agentic RAG IT Incident Investigator"
API_VERSION = "1.0.0"


def get_cors_origins() -> list[str]:
    """Read comma-separated allowed browser origins without loading a .env file."""
    return [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]