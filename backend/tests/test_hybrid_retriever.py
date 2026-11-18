"""Tests for combining independent semantic and BM25 retrieval results."""

import unittest
from unittest.mock import patch

from app.rag.hybrid_retriever import hybrid_search


class HybridRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.semantic_results = [
            {
                "chunk_id": "shared-chunk",
                "text": "Semantic match",
                "metadata": {"incident_id": "INC-1", "severity": "HIGH"},
                "distance": 0.25,
            },
            {
                "chunk_id": "semantic-only",
                "text": "Another semantic match",
                "metadata": {"incident_id": "INC-2"},
                "distance": 0.5,
            },
        ]
        self.bm25_results = [
            {
                "chunk_id": "shared-chunk",
                "text": "Keyword match",
                "metadata": {"incident_id": "INC-1", "severity": "HIGH"},
                "score": 8.75,
            },
            {
                "chunk_id": "bm25-only",
                "text": "Another keyword match",
                "metadata": {"incident_id": "INC-3"},
                "score": 4.25,
            },
        ]

    def test_calls_both_retrievers_with_same_query_and_top_k(self) -> None:
        query = "Payment API database errors"
        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                return_value=self.semantic_results,
            ) as semantic,
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                return_value=self.bm25_results,
            ) as bm25,
        ):
            hybrid_search(query, top_k=3)

        semantic.assert_called_once_with(query, top_k=3)
        bm25.assert_called_once_with(query, top_k=3)

    def test_returns_both_result_sets_with_retrieval_method_labels(self) -> None:
        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                return_value=self.semantic_results,
            ),
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                return_value=self.bm25_results,
            ),
        ):
            results = hybrid_search("database error", top_k=2)

        self.assertEqual(results["query"], "database error")
        self.assertEqual(len(results["semantic_results"]), 2)
        self.assertEqual(len(results["bm25_results"]), 2)
        self.assertTrue(
            all(item["retrieval_method"] == "semantic"
                for item in results["semantic_results"])
        )
        self.assertTrue(
            all(item["retrieval_method"] == "bm25"
                for item in results["bm25_results"])
        )

    def test_preserves_original_score_types_and_metadata(self) -> None:
        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                return_value=self.semantic_results,
            ),
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                return_value=self.bm25_results,
            ),
        ):
            results = hybrid_search("database error")

        semantic = results["semantic_results"][0]
        bm25 = results["bm25_results"][0]
        self.assertEqual(semantic["distance"], 0.25)
        self.assertNotIn("score", semantic)
        self.assertEqual(bm25["score"], 8.75)
        self.assertNotIn("distance", bm25)
        self.assertEqual(
            semantic["metadata"],
            {"incident_id": "INC-1", "severity": "HIGH"},
        )
        self.assertEqual(bm25["metadata"], semantic["metadata"])

    def test_retains_duplicate_chunk_ids_as_separate_candidates(self) -> None:
        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                return_value=self.semantic_results,
            ),
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                return_value=self.bm25_results,
            ),
        ):
            results = hybrid_search("database error")

        candidates = [
            candidate
            for candidate in results["candidates"]
            if candidate["chunk_id"] == "shared-chunk"
        ]
        self.assertEqual(len(candidates), 2)
        self.assertEqual(
            [candidate["retrieval_method"] for candidate in candidates],
            ["semantic", "bm25"],
        )
        self.assertEqual(len(results["candidates"]), 4)

    def test_rejects_empty_or_invalid_query_and_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            hybrid_search(" ")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            hybrid_search(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "positive integer"):
            hybrid_search("database error", top_k=0)

    def test_propagates_retriever_failures(self) -> None:
        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                side_effect=RuntimeError("semantic retrieval failed"),
            ),
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                return_value=self.bm25_results,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "semantic retrieval failed"):
                hybrid_search("database error")

        with (
            patch(
                "app.rag.hybrid_retriever.semantic_search",
                return_value=self.semantic_results,
            ),
            patch(
                "app.rag.hybrid_retriever.bm25_search",
                side_effect=RuntimeError("BM25 retrieval failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "BM25 retrieval failed"):
                hybrid_search("database error")


if __name__ == "__main__":
    unittest.main()
