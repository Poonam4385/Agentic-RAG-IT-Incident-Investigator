"""Central configuration for historical incident chunking."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_CHUNK_SIZE = 224
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_EMBEDDING_MAX_TOKENS = 256
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class ChunkingConfigurationError(ValueError):
    """Raised when chunking settings are invalid."""


def _environment_integer(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ChunkingConfigurationError(
            f"{name} must be an integer, received {value!r}"
        ) from error


@dataclass(frozen=True)
class ChunkingSettings:
    """Validated runtime settings shared by the chunking pipeline."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    embedding_max_tokens: int = DEFAULT_EMBEDDING_MAX_TOKENS
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ChunkingConfigurationError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0:
            raise ChunkingConfigurationError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ChunkingConfigurationError(
                "chunk_overlap must be smaller than chunk_size"
            )
        if self.embedding_max_tokens <= 0:
            raise ChunkingConfigurationError(
                "embedding_max_tokens must be greater than zero"
            )
        if self.chunk_size > self.embedding_max_tokens:
            raise ChunkingConfigurationError(
                "chunk_size cannot exceed embedding_max_tokens"
            )
        if not self.embedding_model.strip():
            raise ChunkingConfigurationError("embedding_model cannot be empty")

    @classmethod
    def from_environment(cls) -> ChunkingSettings:
        """Create validated settings from RAG environment variables."""
        local_files_only = os.environ.get(
            "RAG_TOKENIZER_LOCAL_FILES_ONLY", "false"
        ).strip().lower()
        if local_files_only not in {"true", "false", "1", "0", "yes", "no"}:
            raise ChunkingConfigurationError(
                "RAG_TOKENIZER_LOCAL_FILES_ONLY must be a boolean value"
            )
        return cls(
            chunk_size=_environment_integer("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
            chunk_overlap=_environment_integer(
                "RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP
            ),
            embedding_max_tokens=_environment_integer(
                "RAG_EMBEDDING_MAX_TOKENS", DEFAULT_EMBEDDING_MAX_TOKENS
            ),
            embedding_model=os.environ.get(
                "RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
            ),
            local_files_only=local_files_only in {"true", "1", "yes"},
        )
