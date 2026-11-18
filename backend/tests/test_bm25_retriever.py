"""Tests for BM25 keyword retrieval over incident chunks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

import app.rag.bm25_retriever as bm25_module
from app.rag.bm25_retriever import (
    CHUNKS_FILE,
    bm25_search,
    build_bm25_retriever,
    load_chunk_documents,
    tokenize,
)


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.input_file = Path(self.temporary_directory.name) / "chunks.jsonl"
        self.chunks = [
            {
                "chunk_id": "payment-1",
                "text": "payment-api returned HTTP 503 after ConnectionTimeout",
                "metadata": {"incident_id": "INC-1", "severity": "HIGH"},
            },
            {
                "chunk_id": "payment-2",
                "text": "database connection failures caused high latency",
                "metadata": {"incident_id": "INC-2", "severity": "MEDIUM"},
            },
            {
                "chunk_id": "infra-1",
                "text": "Kubernetes pod terminated with OOMKilled",
                "metadata": {"incident_id": "INC-3", "severity": "HIGH"},
            },
            {
                "chunk_id": "unrelated",
                "text": "Documentation page styling was updated",
                "metadata": {"incident_id": "INC-4", "severity": "LOW"},
            },
        ]
        with self.input_file.open("w", encoding="utf-8") as output:
            for chunk in self.chunks:
                output.write(json.dumps(chunk) + "\n")

    def test_loads_existing_chunk_jsonl_file(self) -> None:
        documents = load_chunk_documents()

        self.assertTrue(CHUNKS_FILE.is_file())
        self.assertEqual(len(documents), 1836)
        self.assertIsInstance(documents[0], Document)

    def test_converts_chunk_fields_to_langchain_documents(self) -> None:
        documents = load_chunk_documents(self.input_file)

        self.assertEqual(len(documents), len(self.chunks))
        self.assertEqual(documents[0].page_content, self.chunks[0]["text"])
        self.assertEqual(
            documents[0].metadata,
            {**self.chunks[0]["metadata"], "chunk_id": "payment-1"},
        )

    def test_initializes_langchain_bm25_retriever(self) -> None:
        retriever = build_bm25_retriever(
            load_chunk_documents(self.input_file)
        )

        self.assertIsInstance(retriever, BM25Retriever)
        self.assertEqual(len(retriever.docs), len(self.chunks))

    def test_returns_top_k_results_in_descending_score_order(self) -> None:
        retriever = build_bm25_retriever(
            load_chunk_documents(self.input_file)
        )
        with patch.object(bm25_module, "_default_retriever", return_value=retriever):
            results = bm25_search(
                "payment-api database connection high latency",
                top_k=3,
            )
        self.assertEqual(len(results), 3)
        scores = [result["score"] for result in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_returns_expected_structure_and_scores(self) -> None:
        retriever = build_bm25_retriever(
            load_chunk_documents(self.input_file)
        )
        query = "payment-api database connection high latency"
        query_tokens = retriever.preprocess_func(query)
        expected = retriever.vectorizer.get_scores(query_tokens)
        expected_by_id = {
            document.metadata["chunk_id"]: float(score)
            for document, score in zip(retriever.docs, expected)
        }
        with patch.object(bm25_module, "_default_retriever", return_value=retriever):
            results = bm25_search(query, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            set(results[0]),
            {"chunk_id", "text", "metadata", "score"},
        )
        self.assertEqual(results[0]["score"], expected_by_id[results[0]["chunk_id"]])
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_exact_hyphenated_keyword_finds_its_chunk(self) -> None:
        retriever = build_bm25_retriever(load_chunk_documents(self.input_file))
        with patch.object(bm25_module, "_default_retriever", return_value=retriever):
            results = bm25_search("payment-api", top_k=1)

        self.assertEqual(results[0]["chunk_id"], "payment-1")

    def test_tokenizer_preserves_technical_identifiers_and_numbers(self) -> None:
        self.assertEqual(
            tokenize("payment-api HTTP 503 ConnectionTimeout OOMKilled pod_12"),
            ["payment-api", "http", "503", "connectiontimeout", "oomkilled", "pod_12"],
        )

    def test_rejects_empty_query_and_non_positive_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            bm25_search("   ")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            bm25_search("database error", top_k=0)
        retriever = build_bm25_retriever(load_chunk_documents(self.input_file))
        with patch.object(bm25_module, "_default_retriever", return_value=retriever):
            with self.assertRaisesRegex(ValueError, "searchable terms"):
                bm25_search("!!!")


if __name__ == "__main__":
    unittest.main()
