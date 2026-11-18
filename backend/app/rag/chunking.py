"""Token-aware chunking for historical incident documents."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import statistics
from copy import deepcopy
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.chunking_config import (
    ChunkingSettings,
)

logger = logging.getLogger(__name__)

CHUNKING_STRATEGY = "recursive_character_token_aware"
SPLITTER_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class ChunkingError(Exception):
    """Base exception for historical incident chunking failures."""


class TokenizerInitializationError(ChunkingError):
    """Raised when the configured Hugging Face tokenizer cannot be loaded."""


class ChunkProcessingError(ChunkingError):
    """Raised when a source document cannot be chunked without losing text."""


class ChunkValidationError(ChunkingError):
    """Raised when one or more output chunks violate pipeline invariants."""


class HistoricalIncidentChunker:
    """Split LangChain Documents using the configured model tokenizer."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        embedding_max_tokens: int | None = None,
        embedding_model: str | None = None,
        *,
        tokenizer: Any | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        defaults = ChunkingSettings.from_environment()
        self.settings = ChunkingSettings(
            chunk_size=defaults.chunk_size if chunk_size is None else chunk_size,
            chunk_overlap=(
                defaults.chunk_overlap if chunk_overlap is None else chunk_overlap
            ),
            embedding_max_tokens=(
                defaults.embedding_max_tokens
                if embedding_max_tokens is None
                else embedding_max_tokens
            ),
            embedding_model=(
                defaults.embedding_model
                if embedding_model is None
                else embedding_model
            ),
            local_files_only=(
                defaults.local_files_only
                if local_files_only is None
                else local_files_only
            ),
        )
        self.chunk_size = self.settings.chunk_size
        self.chunk_overlap = self.settings.chunk_overlap
        self.embedding_max_tokens = self.settings.embedding_max_tokens
        self.embedding_model = self.settings.embedding_model
        self.tokenizer = (
            tokenizer if tokenizer is not None else self._load_tokenizer()
        )
        self._splitter = self._create_splitter()
        self._parent_metadata: dict[str, dict[str, Any]] = {}
        self._processed_documents: dict[str, int] = {}
        self._summary = self._empty_summary()

    def _load_tokenizer(self) -> Any:
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                self.embedding_model,
                local_files_only=self.settings.local_files_only,
            )
        except Exception as error:
            offline_hint = (
                " The tokenizer is configured for local-only loading."
                if self.settings.local_files_only
                else " Check model access and network connectivity, or set "
                "RAG_TOKENIZER_LOCAL_FILES_ONLY=true to require a local cache."
            )
            raise TokenizerInitializationError(
                f"Unable to load tokenizer for {self.embedding_model!r}."
                f"{offline_hint} ({type(error).__name__})"
            ) from error

    def _create_splitter(self) -> RecursiveCharacterTextSplitter:
        factory = getattr(
            RecursiveCharacterTextSplitter, "from_huggingface_tokenizer", None
        )
        if factory is None:
            raise TokenizerInitializationError(
                "The installed langchain-text-splitters does not provide "
                "from_huggingface_tokenizer"
            )
        try:
            return factory(
                self.tokenizer,
                chunk_size=min(self.chunk_size, self.embedding_max_tokens),
                chunk_overlap=self.chunk_overlap,
                separators=SPLITTER_SEPARATORS,
                keep_separator=True,
                strip_whitespace=True,
            )
        except Exception as error:
            raise TokenizerInitializationError(
                "Unable to initialize the Hugging Face token-aware text splitter "
                f"for {self.embedding_model!r} ({type(error).__name__})"
            ) from error

    def chunk_documents(
        self, documents: Sequence[Document]
    ) -> list[Document]:
        """Chunk input documents, reporting every source that cannot be handled."""
        self._summary = self._empty_summary()
        self._parent_metadata = {}
        self._processed_documents = {}
        self._summary["input_documents"] = len(documents)

        snapshots = [
            (document.page_content, deepcopy(document.metadata), document.id)
            if isinstance(document, Document)
            else None
            for document in documents
        ]
        identity_counts = Counter(
            self._parent_identity(document)
            for document in documents
            if isinstance(document, Document)
        )
        identity_occurrences: Counter[str] = Counter()
        chunks: list[Document] = []

        for document_index, document in enumerate(documents):
            if not isinstance(document, Document):
                self._record_failure(
                    f"input_{document_index}",
                    "Input is not a langchain_core Document",
                )
                continue
            base_identity = self._parent_identity(document)
            identity_occurrences[base_identity] += 1
            parent_identity = base_identity
            if identity_counts[base_identity] > 1:
                parent_identity = (
                    f"{base_identity}__duplicate_{identity_occurrences[base_identity]:03d}"
                )

            text = document.page_content
            if not text or not text.strip():
                self._summary["empty_input_documents"] += 1
                self._record_failure(parent_identity, "Document content is empty")
                continue

            try:
                pieces = self._split_and_validate_source(text)
                total_chunks = len(pieces)
                parent_metadata = self._normalize_metadata(document.metadata)
                if "document_id" not in parent_metadata:
                    parent_metadata["document_id"] = base_identity
                parent_metadata["parent_document_id"] = parent_identity
                self._parent_metadata[parent_identity] = {
                    key: value
                    for key, value in parent_metadata.items()
                    if key not in {
                        "chunk_id",
                        "chunk_index",
                        "total_chunks",
                        "chunk_size",
                        "chunk_overlap",
                        "chunking_strategy",
                        "embedding_model",
                        "parent_document_id",
                    }
                }

                for chunk_index, piece in enumerate(pieces):
                    metadata = dict(parent_metadata)
                    chunk_id = f"{parent_identity}_chunk_{chunk_index:03d}"
                    metadata.update(
                        {
                            "chunk_id": chunk_id,
                            "chunk_index": chunk_index,
                            "total_chunks": total_chunks,
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.chunk_overlap,
                            "chunking_strategy": CHUNKING_STRATEGY,
                            "embedding_model": self.embedding_model,
                        }
                    )
                    chunks.append(
                        Document(
                            id=chunk_id,
                            page_content=piece,
                            metadata=metadata,
                        )
                    )
                self._processed_documents[parent_identity] = total_chunks
            except ChunkProcessingError as error:
                self._record_failure(parent_identity, str(error))
            except Exception as error:
                self._record_failure(
                    parent_identity,
                    f"Unexpected chunking error ({type(error).__name__})",
                )

        self._summary["source_documents_unchanged"] = all(
            snapshot is None
            or (
                document.page_content == snapshot[0]
                and document.metadata == snapshot[1]
                and document.id == snapshot[2]
            )
            for document, snapshot in zip(documents, snapshots)
        )
        self._refresh_summary(chunks)
        self.validate_chunks(chunks)
        return chunks

    def _split_and_validate_source(self, text: str) -> list[str]:
        pieces: list[str] = []
        for candidate in self._splitter.split_text(text):
            pieces.extend(self._split_oversized(candidate))
        pieces = [piece for piece in pieces if piece.strip()]
        if not pieces:
            raise ChunkProcessingError("Splitter produced no non-empty chunks")
        if not self._source_text_is_covered(text, pieces):
            raise ChunkProcessingError(
                "Splitter output did not preserve all non-whitespace source text"
            )
        return pieces

    def _split_oversized(self, text: str, depth: int = 0) -> list[str]:
        body_tokens = self._count_tokens(text, add_special_tokens=False)
        input_tokens = self._count_tokens(text, add_special_tokens=True)
        if (
            body_tokens <= self.chunk_size
            and input_tokens <= self.embedding_max_tokens
        ):
            return [text]
        if depth >= 32:
            raise ChunkProcessingError(
                "Unable to split oversized text safely within 32 recursive passes"
            )

        smaller_pieces = self._splitter.split_text(text)
        if len(smaller_pieces) < 2 or smaller_pieces == [text]:
            raise ChunkProcessingError(
                "Tokenizer-aware recursive splitting could not reduce an "
                "oversized chunk"
            )

        output: list[str] = []
        for smaller_piece in smaller_pieces:
            output.extend(self._split_oversized(smaller_piece, depth + 1))
        return output

    def _count_tokens(self, text: str, *, add_special_tokens: bool) -> int:
        return len(
            self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        )

    def validate_chunks(self, chunks: Sequence[Document]) -> bool:
        """Validate chunk content, IDs, indexes, parent metadata, and token limits."""
        errors: list[str] = []
        chunk_ids = [
            str(chunk.metadata.get("chunk_id", ""))
            for chunk in chunks
            if isinstance(chunk, Document)
        ]
        duplicate_ids = [
            chunk_id
            for chunk_id, count in Counter(chunk_ids).items()
            if not chunk_id or count > 1
        ]
        if duplicate_ids:
            errors.append(f"Duplicate or empty chunk IDs: {duplicate_ids[:5]}")

        grouped: dict[str, list[Document]] = defaultdict(list)
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Document):
                errors.append(f"Chunk at position {index} is not a LangChain Document")
                continue
            if not chunk.page_content or not chunk.page_content.strip():
                errors.append(f"Chunk at position {index} has empty page_content")
                continue

            metadata = chunk.metadata
            parent_identity = metadata.get("parent_document_id")
            if not isinstance(parent_identity, str) or not parent_identity:
                errors.append(f"Chunk at position {index} has no parent identity")
                continue
            grouped[parent_identity].append(chunk)

            if metadata.get("chunk_id") != chunk.id:
                errors.append(f"Chunk ID mismatch at position {index}")
            if "incident_id" in self._parent_metadata.get(parent_identity, {}):
                if metadata.get("incident_id") != self._parent_metadata[
                    parent_identity
                ]["incident_id"]:
                    errors.append(f"Incident ID was not preserved for {chunk.id}")
            for key, expected_value in self._parent_metadata.get(
                parent_identity, {}
            ).items():
                if metadata.get(key) != expected_value:
                    errors.append(f"Parent metadata {key!r} changed for {chunk.id}")

            body_tokens = self._count_tokens(
                chunk.page_content, add_special_tokens=False
            )
            input_tokens = self._count_tokens(
                chunk.page_content, add_special_tokens=True
            )
            if body_tokens > self.chunk_size:
                errors.append(
                    f"{chunk.id} has {body_tokens} body tokens; "
                    f"limit is {self.chunk_size}"
                )
            if input_tokens > self.embedding_max_tokens:
                errors.append(
                    f"{chunk.id} has {input_tokens} embedding-input tokens; "
                    f"limit is {self.embedding_max_tokens}"
                )

        for parent_identity, parent_chunks in grouped.items():
            indexes = [chunk.metadata.get("chunk_index") for chunk in parent_chunks]
            expected_total = len(parent_chunks)
            if indexes != list(range(expected_total)):
                errors.append(
                    f"Chunk indexes are not sequential for {parent_identity}"
                )
            if any(
                chunk.metadata.get("total_chunks") != expected_total
                for chunk in parent_chunks
            ):
                errors.append(f"Incorrect total_chunks for {parent_identity}")

        if (
            len(self._processed_documents)
            + len(self._summary["failed_documents"])
            != self._summary["input_documents"]
        ):
            errors.append("One or more input documents were not accounted for")
        if not self._summary["source_documents_unchanged"]:
            errors.append("Source documents were modified during chunking")

        if errors:
            raise ChunkValidationError("; ".join(errors))
        return True

    def get_chunking_summary(self) -> dict[str, Any]:
        """Return a defensive copy of the latest chunking audit."""
        return deepcopy(self._summary)

    def _refresh_summary(self, chunks: Sequence[Document]) -> None:
        body_counts = [
            self._count_tokens(chunk.page_content, add_special_tokens=False)
            for chunk in chunks
        ]
        embedding_counts = [
            self._count_tokens(chunk.page_content, add_special_tokens=True)
            for chunk in chunks
        ]
        fingerprints = [
            hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()
            for chunk in chunks
        ]
        fingerprint_documents: dict[str, set[str]] = defaultdict(set)
        fingerprint_counts: Counter[str] = Counter()
        fingerprint_by_document: Counter[tuple[str, str]] = Counter()
        for chunk, fingerprint in zip(chunks, fingerprints):
            parent_id = str(chunk.metadata.get("parent_document_id", ""))
            fingerprint_documents[fingerprint].add(parent_id)
            fingerprint_counts[fingerprint] += 1
            fingerprint_by_document[(parent_id, fingerprint)] += 1

        duplicate_same_document = sum(
            count - 1
            for count in fingerprint_by_document.values()
            if count > 1
        )
        duplicate_cross_document = sum(
            1
            for document_ids in fingerprint_documents.values()
            if len(document_ids) > 1
        )
        duplicate_fingerprints = sum(
            1 for count in fingerprint_counts.values() if count > 1
        )
        chunk_id_counts = Counter(
            str(chunk.metadata.get("chunk_id", "")) for chunk in chunks
        )
        duplicate_chunk_ids = sum(
            count - 1 for count in chunk_id_counts.values() if count > 1
        )

        chunks_per_document = list(self._processed_documents.values())
        average_chunks = (
            statistics.mean(chunks_per_document) if chunks_per_document else 0.0
        )
        high_count_threshold = (
            math.ceil(
                average_chunks
                + 2 * statistics.pstdev(chunks_per_document)
            )
            if chunks_per_document
            else 0
        )
        unusual_documents = [
            {"document_id": identity, "chunk_count": count}
            for identity, count in self._processed_documents.items()
            if count > high_count_threshold
        ]

        self._summary.update(
            {
                "successfully_processed_documents": len(self._processed_documents),
                "failed_document_count": len(self._summary["failed_documents"]),
                "total_output_chunks": len(chunks),
                "average_chunks_per_document": average_chunks,
                "minimum_chunks_per_document": (
                    min(chunks_per_document) if chunks_per_document else 0
                ),
                "maximum_chunks_per_document": (
                    max(chunks_per_document) if chunks_per_document else 0
                ),
                "average_body_tokens": (
                    statistics.mean(body_counts) if body_counts else 0.0
                ),
                "median_body_tokens": (
                    statistics.median(body_counts) if body_counts else 0.0
                ),
                "p95_body_tokens": self._percentile(body_counts, 0.95),
                "p99_body_tokens": self._percentile(body_counts, 0.99),
                "minimum_body_tokens": min(body_counts) if body_counts else 0,
                "maximum_body_tokens": max(body_counts) if body_counts else 0,
                "chunks_below_50_tokens": sum(count < 50 for count in body_counts),
                "chunks_below_100_tokens": sum(count < 100 for count in body_counts),
                "chunks_above_body_limit": sum(
                    count > self.chunk_size for count in body_counts
                ),
                "chunks_above_embedding_limit": sum(
                    count > self.embedding_max_tokens for count in embedding_counts
                ),
                "maximum_embedding_input_tokens": (
                    max(embedding_counts) if embedding_counts else 0
                ),
                "empty_chunks": sum(
                    not chunk.page_content.strip() for chunk in chunks
                ),
                "duplicate_chunk_ids": duplicate_chunk_ids,
                "duplicate_content_fingerprints": duplicate_fingerprints,
                "same_document_duplicate_chunks": duplicate_same_document,
                "cross_document_duplicate_chunks": duplicate_cross_document,
                "documents_with_unusually_high_chunk_counts": unusual_documents,
                "high_chunk_count_threshold": high_count_threshold,
            }
        )

    @staticmethod
    def _percentile(values: Sequence[int], percentile: float) -> int:
        if not values:
            return 0
        ordered = sorted(values)
        return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]

    @staticmethod
    def _source_text_is_covered(source: str, pieces: Sequence[str]) -> bool:
        source_characters = (character for character in source if not character.isspace())
        source_iterator = iter(source_characters)
        next_source = next(source_iterator, None)
        if next_source is None:
            return True
        for character in "".join(pieces):
            if character.isspace():
                continue
            if character == next_source:
                next_source = next(source_iterator, None)
                if next_source is None:
                    return True
        return False

    @staticmethod
    def _parent_identity(document: Document) -> str:
        metadata = document.metadata
        for field in ("incident_id", "document_id"):
            value = metadata.get(field)
            if value is not None and str(value).strip():
                return str(value).strip()
        if document.id:
            return str(document.id)
        digest = hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()
        return f"document_{digest[:16]}"

    @classmethod
    def _normalize_metadata(
        cls, metadata: Mapping[str, Any]
    ) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key, value in metadata.items():
            safe_value = cls._metadata_value(value)
            if safe_value is not None:
                normalized[str(key)] = safe_value
        return normalized

    @classmethod
    def _metadata_value(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, (list, tuple)):
            normalized = [cls._metadata_value(item) for item in value]
            if all(
                isinstance(item, (str, bool, int, float))
                for item in normalized
            ):
                return normalized
            return json.dumps(normalized, ensure_ascii=False, sort_keys=True, default=str)
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

    def _record_failure(self, document_id: str, reason: str) -> None:
        failure = {"document_id": document_id, "reason": reason}
        self._summary["failed_documents"].append(failure)
        logger.error(
            "Unable to chunk source document %s: %s",
            document_id,
            reason,
        )

    def _empty_summary(self) -> dict[str, Any]:
        return {
            "input_documents": 0,
            "empty_input_documents": 0,
            "successfully_processed_documents": 0,
            "failed_document_count": 0,
            "failed_documents": [],
            "total_output_chunks": 0,
            "average_chunks_per_document": 0.0,
            "minimum_chunks_per_document": 0,
            "maximum_chunks_per_document": 0,
            "average_body_tokens": 0.0,
            "median_body_tokens": 0.0,
            "p95_body_tokens": 0,
            "p99_body_tokens": 0,
            "minimum_body_tokens": 0,
            "maximum_body_tokens": 0,
            "chunks_below_50_tokens": 0,
            "chunks_below_100_tokens": 0,
            "chunks_above_body_limit": 0,
            "chunks_above_embedding_limit": 0,
            "maximum_embedding_input_tokens": 0,
            "empty_chunks": 0,
            "duplicate_chunk_ids": 0,
            "duplicate_content_fingerprints": 0,
            "same_document_duplicate_chunks": 0,
            "cross_document_duplicate_chunks": 0,
            "documents_with_unusually_high_chunk_counts": [],
            "high_chunk_count_threshold": 0,
            "source_documents_unchanged": True,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_max_tokens": self.embedding_max_tokens,
            "embedding_model": self.embedding_model,
        }

    def format_summary(self) -> str:
        """Return the audit summary in a human-readable report."""
        summary = self.get_chunking_summary()
        lines = [
            "DOCUMENT CHUNKING AUDIT",
            f"- Input documents: {summary['input_documents']}",
            "- Successfully processed documents: "
            f"{summary['successfully_processed_documents']}",
            f"- Failed documents: {summary['failed_document_count']}",
            f"- Empty input documents: {summary['empty_input_documents']}",
            "- Source documents unchanged: "
            f"{summary['source_documents_unchanged']}",
            f"- Total output chunks: {summary['total_output_chunks']}",
            "- Average chunks per document: "
            f"{summary['average_chunks_per_document']:.2f}",
            "- Minimum chunks per document: "
            f"{summary['minimum_chunks_per_document']}",
            "- Maximum chunks per document: "
            f"{summary['maximum_chunks_per_document']}",
            "- Average body tokens: "
            f"{summary['average_body_tokens']:.2f}",
            "- Median body tokens: "
            f"{summary['median_body_tokens']}",
            f"- P95 body tokens: {summary['p95_body_tokens']}",
            f"- P99 body tokens: {summary['p99_body_tokens']}",
            f"- Minimum body tokens: {summary['minimum_body_tokens']}",
            f"- Maximum body tokens: {summary['maximum_body_tokens']}",
            f"- Maximum embedding input tokens: "
            f"{summary['maximum_embedding_input_tokens']}",
            f"- Chunks below 50 tokens: {summary['chunks_below_50_tokens']}",
            f"- Chunks below 100 tokens: {summary['chunks_below_100_tokens']}",
            "- Chunks above target body size: "
            f"{summary['chunks_above_body_limit']}",
            "- Chunks above embedding input limit: "
            f"{summary['chunks_above_embedding_limit']}",
            f"- Empty chunks: {summary['empty_chunks']}",
            f"- Duplicate chunk IDs: {summary['duplicate_chunk_ids']}",
            "- Duplicate content fingerprints: "
            f"{summary['duplicate_content_fingerprints']}",
            "- Same-document duplicate chunks: "
            f"{summary['same_document_duplicate_chunks']}",
            "- Cross-document duplicate chunks: "
            f"{summary['cross_document_duplicate_chunks']}",
            "- Documents with unusually high chunk counts: "
            f"{summary['documents_with_unusually_high_chunk_counts']}",
        ]
        return "\n".join(lines)


def main() -> int:
    """Load incidents, chunk them, validate output, and print an audit."""
    from app.rag.document_loader import HistoricalIncidentLoader

    try:
        loader = HistoricalIncidentLoader()
        source_documents = loader.convert_to_documents(loader.load())
        chunker = HistoricalIncidentChunker()
        chunks = chunker.chunk_documents(source_documents)
        chunker.validate_chunks(chunks)
    except Exception as error:
        logger.exception("Historical incident chunking failed")
        print(f"Chunking failed: {type(error).__name__}: {error}")
        return 1

    print(chunker.format_summary())
    for index, chunk in enumerate(chunks[:2], start=1):
        print(f"\n--- Sample chunk {index} ---")
        print(chunk.page_content)
        print(f"Metadata: {chunk.metadata}")

    return 0 if chunker.get_chunking_summary()["failed_document_count"] == 0 else 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
