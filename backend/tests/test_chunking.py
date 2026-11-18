"""Tests for tokenizer-aware historical incident chunking."""

from __future__ import annotations

import re
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from app.rag.chunking import (
    HistoricalIncidentChunker,
    TokenizerInitializationError,
)
from app.rag.chunking_config import (
    ChunkingConfigurationError,
    ChunkingSettings,
)


class FakeTokenizer(PreTrainedTokenizerFast):
    """Small deterministic tokenizer for offline unit tests."""

    def __init__(self, special_tokens: int = 2) -> None:
        markers = [f"[SPECIAL_{index}]" for index in range(special_tokens)]
        vocabulary = {"[UNK]": 0}
        vocabulary.update(
            {marker: index + 1 for index, marker in enumerate(markers)}
        )
        backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        backend.pre_tokenizer = Split(
            Regex(r"\w{1,4}|[^\w\s]"),
            behavior="isolated",
        )
        if markers:
            backend.post_processor = TemplateProcessing(
                single="$A " + " ".join(markers),
                pair="$A " + " ".join(markers) + " $B " + " ".join(markers),
                special_tokens=[
                    (marker, vocabulary[marker]) for marker in markers
                ],
            )
        super().__init__(
            tokenizer_object=backend,
            unk_token="[UNK]",
            additional_special_tokens=markers,
        )


def create_document(
    text: str = "Incident Title:\nAPI failure",
    incident_id: str | None = "INC-TEST-001",
    metadata: dict[str, object] | None = None,
) -> Document:
    document_metadata = dict(metadata or {})
    if incident_id is not None:
        document_metadata["incident_id"] = incident_id
        document_metadata["document_id"] = incident_id
    document_metadata.setdefault("company", "Example")
    document_metadata.setdefault("severity", "HIGH")
    return Document(page_content=text, metadata=document_metadata)


class HistoricalIncidentChunkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = FakeTokenizer()

    def chunker(
        self,
        chunk_size: int = 224,
        chunk_overlap: int = 40,
        embedding_max_tokens: int = 256,
        tokenizer: FakeTokenizer | None = None,
    ) -> HistoricalIncidentChunker:
        return HistoricalIncidentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_max_tokens=embedding_max_tokens,
            tokenizer=tokenizer or self.tokenizer,
        )

    def test_short_document_produces_one_chunk(self) -> None:
        chunker = self.chunker()

        chunks = chunker.chunk_documents([create_document()])

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_content, "Incident Title:\nAPI failure")

    def test_long_document_produces_multiple_chunks(self) -> None:
        text = "Incident Title:\n" + " ".join(f"word{index}" for index in range(500))

        chunks = self.chunker(chunk_size=40, chunk_overlap=8).chunk_documents(
            [create_document(text)]
        )

        self.assertGreater(len(chunks), 1)

    def test_chunks_respect_token_body_limit(self) -> None:
        text = " ".join(f"token{index}" for index in range(400))
        chunker = self.chunker(chunk_size=32, chunk_overlap=6, embedding_max_tokens=40)

        chunks = chunker.chunk_documents([create_document(text)])

        self.assertTrue(
            all(
                len(self.tokenizer.encode(chunk.page_content, add_special_tokens=False))
                <= 32
                for chunk in chunks
            )
        )

    def test_overlap_is_present_between_adjacent_chunks(self) -> None:
        text = " ".join(f"word{index}" for index in range(100))
        chunks = self.chunker(chunk_size=20, chunk_overlap=5).chunk_documents(
            [create_document(text)]
        )

        left_tokens = re.findall(r"\w+|[^\w\s]", chunks[0].page_content)
        right_tokens = re.findall(r"\w+|[^\w\s]", chunks[1].page_content)
        self.assertTrue(
            any(
                left_tokens[-size:] == right_tokens[:size]
                for size in range(1, min(5, len(left_tokens), len(right_tokens)) + 1)
            )
        )

    def test_complete_embedding_input_respects_maximum(self) -> None:
        tokenizer = FakeTokenizer(special_tokens=10)
        chunker = self.chunker(
            chunk_size=30,
            chunk_overlap=5,
            embedding_max_tokens=32,
            tokenizer=tokenizer,
        )
        chunks = chunker.chunk_documents(
            [create_document(" ".join(f"token{index}" for index in range(100)))]
        )

        self.assertTrue(
            all(
                len(tokenizer.encode(chunk.page_content, True)) <= 32
                for chunk in chunks
            )
        )

    def test_section_headings_are_preserved(self) -> None:
        text = (
            "Incident Title:\nPayment API failure\n\n"
            "Symptoms and Logs:\nThe payment API returned errors.\n\n"
            "Root Cause Analysis:\nThe connection pool was exhausted.\n\n"
            "Remediation:\nIncrease the connection pool."
        )
        chunks = self.chunker(chunk_size=18, chunk_overlap=3).chunk_documents(
            [create_document(text)]
        )
        combined = "\n".join(chunk.page_content for chunk in chunks)

        for heading in (
            "Incident Title:",
            "Symptoms and Logs:",
            "Root Cause Analysis:",
            "Remediation:",
        ):
            self.assertIn(heading, combined)

    def test_parent_metadata_is_preserved(self) -> None:
        document = create_document(
            "A sufficiently long incident " * 20,
            metadata={"service_stack": ["API", "Database"], "source_file": "db.csv"},
        )
        chunks = self.chunker(chunk_size=15, chunk_overlap=3).chunk_documents(
            [document]
        )

        for chunk in chunks:
            self.assertEqual(chunk.metadata["incident_id"], "INC-TEST-001")
            self.assertEqual(chunk.metadata["company"], "Example")
            self.assertEqual(chunk.metadata["service_stack"], ["API", "Database"])
            self.assertEqual(chunk.metadata["source_file"], "db.csv")
            self.assertEqual(chunk.metadata["chunk_size"], 15)
            self.assertEqual(chunk.metadata["chunk_overlap"], 3)
            self.assertEqual(chunk.metadata["embedding_model"], "sentence-transformers/all-MiniLM-L6-v2")

    def test_chunk_ids_are_unique(self) -> None:
        text = " ".join(f"token{index}" for index in range(200))
        chunks = self.chunker(chunk_size=25, chunk_overlap=5).chunk_documents(
            [create_document(text)]
        )

        chunk_ids = [chunk.id for chunk in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

    def test_chunk_ids_are_deterministic(self) -> None:
        text = " ".join(f"token{index}" for index in range(100))
        chunker = self.chunker(chunk_size=20, chunk_overlap=4)

        first = chunker.chunk_documents([create_document(text)])
        second = chunker.chunk_documents([create_document(text)])

        self.assertEqual([chunk.id for chunk in first], [chunk.id for chunk in second])
        self.assertEqual(
            [chunk.page_content for chunk in first],
            [chunk.page_content for chunk in second],
        )

    def test_chunk_indexes_and_totals_are_sequential(self) -> None:
        text = " ".join(f"token{index}" for index in range(150))
        chunks = self.chunker(chunk_size=25, chunk_overlap=5).chunk_documents(
            [create_document(text)]
        )

        self.assertEqual(
            [chunk.metadata["chunk_index"] for chunk in chunks],
            list(range(len(chunks))),
        )
        self.assertTrue(
            all(chunk.metadata["total_chunks"] == len(chunks) for chunk in chunks)
        )

    def test_empty_document_is_reported_without_empty_chunk(self) -> None:
        chunker = self.chunker()

        chunks = chunker.chunk_documents([create_document("")])

        self.assertEqual(chunks, [])
        self.assertEqual(chunker.get_chunking_summary()["empty_input_documents"], 1)
        self.assertEqual(chunker.get_chunking_summary()["failed_document_count"], 1)

    def test_whitespace_document_is_reported(self) -> None:
        chunker = self.chunker()

        chunks = chunker.chunk_documents([create_document(" \r\n\t ")])

        self.assertEqual(chunks, [])
        self.assertEqual(chunker.get_chunking_summary()["empty_input_documents"], 1)

    def test_unicode_text_is_preserved_and_chunked(self) -> None:
        text = "Incident Title:\n支付失败 🚨 — résumé café. " * 30
        chunks = self.chunker(chunk_size=20, chunk_overlap=4).chunk_documents(
            [create_document(text)]
        )

        self.assertTrue(chunks)
        self.assertTrue(any("支付失败" in chunk.page_content for chunk in chunks))
        self.assertTrue(any("🚨" in chunk.page_content for chunk in chunks))

    def test_missing_optional_metadata_uses_deterministic_identity(self) -> None:
        document = Document(page_content="A document without incident metadata")
        chunker = self.chunker()

        chunks = chunker.chunk_documents([document])

        self.assertTrue(chunks[0].metadata["document_id"].startswith("document_"))
        self.assertNotIn("incident_id", chunks[0].metadata)

    def test_multiple_incidents_keep_separate_chunk_indexes(self) -> None:
        text = " ".join(f"word{index}" for index in range(150))
        documents = [
            create_document(text, "INC-1"),
            create_document(text, "INC-2"),
        ]
        chunks = self.chunker(chunk_size=25, chunk_overlap=4).chunk_documents(
            documents
        )

        for incident_id in ("INC-1", "INC-2"):
            incident_chunks = [
                chunk for chunk in chunks if chunk.metadata["incident_id"] == incident_id
            ]
            self.assertEqual(
                [chunk.metadata["chunk_index"] for chunk in incident_chunks],
                list(range(len(incident_chunks))),
            )

    def test_duplicate_fingerprints_are_reported_not_removed(self) -> None:
        document_text = "Repeated incident evidence should remain."
        chunker = self.chunker()
        chunks = chunker.chunk_documents(
            [
                create_document(document_text, "INC-A"),
                create_document(document_text, "INC-B"),
            ]
        )

        self.assertEqual(len(chunks), 2)
        self.assertGreater(
            chunker.get_chunking_summary()["duplicate_content_fingerprints"], 0
        )
        self.assertGreater(
            chunker.get_chunking_summary()["cross_document_duplicate_chunks"], 0
        )

    def test_same_document_duplicate_chunks_are_reported(self) -> None:
        chunker = self.chunker(chunk_size=12, chunk_overlap=2)
        chunks = chunker.chunk_documents(
            [create_document("repeat " * 200, "INC-REPEATED")]
        )

        self.assertGreater(len(chunks), 1)
        self.assertGreater(
            chunker.get_chunking_summary()["same_document_duplicate_chunks"], 0
        )

    def test_very_long_unbroken_string_is_split(self) -> None:
        text = "A" * 4000
        chunks = self.chunker(chunk_size=25, chunk_overlap=5).chunk_documents(
            [create_document(text)]
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            HistoricalIncidentChunker._source_text_is_covered(
                text, [chunk.page_content for chunk in chunks]
            )
        )

    def test_special_token_overhead_splits_oversized_bodies(self) -> None:
        tokenizer = FakeTokenizer(special_tokens=12)
        chunker = self.chunker(
            chunk_size=28,
            chunk_overlap=4,
            embedding_max_tokens=32,
            tokenizer=tokenizer,
        )
        chunks = chunker.chunk_documents(
            [create_document(" ".join(f"item{index}" for index in range(80)))]
        )

        self.assertTrue(
            all(
                len(tokenizer.encode(chunk.page_content, True)) <= 32
                for chunk in chunks
            )
        )

    def test_original_documents_remain_unchanged(self) -> None:
        document = create_document(
            " ".join(f"word{index}" for index in range(100)),
            metadata={"incident_id": "INC-ORIGINAL", "nested": {"keep": True}},
        )
        original_page_content = document.page_content
        original_metadata = dict(document.metadata)
        original_id = document.id

        chunker = self.chunker(chunk_size=20, chunk_overlap=4)
        chunker.chunk_documents([document])

        self.assertEqual(document.page_content, original_page_content)
        self.assertEqual(document.metadata, original_metadata)
        self.assertEqual(document.id, original_id)
        self.assertTrue(chunker.get_chunking_summary()["source_documents_unchanged"])

    def test_invalid_chunk_size_is_rejected(self) -> None:
        with self.assertRaises(ChunkingConfigurationError):
            self.chunker(chunk_size=0)

    def test_invalid_overlap_is_rejected(self) -> None:
        with self.assertRaises(ChunkingConfigurationError):
            self.chunker(chunk_size=20, chunk_overlap=20)

    def test_initial_chunking_defaults_match_requested_values(self) -> None:
        settings = ChunkingSettings()

        self.assertEqual(settings.chunk_size, 224)
        self.assertEqual(settings.chunk_overlap, 40)
        self.assertEqual(settings.embedding_max_tokens, 256)
        self.assertEqual(
            settings.embedding_model,
            "sentence-transformers/all-MiniLM-L6-v2",
        )

    def test_tokenizer_initialization_errors_are_explicit(self) -> None:
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            side_effect=OSError("model unavailable"),
        ):
            with self.assertRaises(TokenizerInitializationError):
                HistoricalIncidentChunker(local_files_only=True)


if __name__ == "__main__":
    unittest.main()
