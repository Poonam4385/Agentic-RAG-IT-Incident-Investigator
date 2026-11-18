"""Tests for the common RRF-backed document retriever."""

import unittest
from unittest.mock import patch

from app.rag.retriever import retrieve_documents


class RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ranked_results = [
            {
                "chunk_id": "shared-chunk",
                "text": "Original incident content",
                "metadata": {"incident_id": "INC-1", "severity": "HIGH"},
                "rrf_score": 0.0325,
                "semantic_rank": 1,
                "bm25_rank": 2,
                "retrieval_sources": ["semantic", "bm25"],
                "distance": 0.25,
                "score": 8.75,
            },
            {
                "chunk_id": "semantic-only",
                "text": "Semantic-only incident",
                "metadata": {"incident_id": "INC-2"},
                "rrf_score": 0.016,
                "semantic_rank": 2,
                "bm25_rank": None,
                "retrieval_sources": ["semantic"],
                "distance": 0.5,
            },
        ]

    def test_calls_ranked_hybrid_search_with_query_and_top_k(self) -> None:
        query = "Payment API database errors"
        with patch(
            "app.rag.retriever.ranked_hybrid_search",
            return_value=self.ranked_results,
        ) as ranked_search:
            retrieve_documents(query, top_k=2)

        ranked_search.assert_called_once_with(query, top_k=2)

    def test_standardizes_documents_and_preserves_original_information(self) -> None:
        with patch(
            "app.rag.retriever.ranked_hybrid_search",
            return_value=self.ranked_results,
        ):
            documents = retrieve_documents("database errors")

        result = documents[0]
        self.assertEqual(result["chunk_id"], "shared-chunk")
        self.assertEqual(result["text"], "Original incident content")
        self.assertEqual(
            result["metadata"],
            {"incident_id": "INC-1", "severity": "HIGH"},
        )
        self.assertEqual(result["score"], 0.0325)
        self.assertEqual(result["retrieval_method"], "hybrid_rrf")
        self.assertEqual(result["rrf_score"], 0.0325)
        self.assertEqual(result["semantic_rank"], 1)
        self.assertEqual(result["bm25_rank"], 2)
        self.assertEqual(result["retrieval_sources"], ["semantic", "bm25"])
        self.assertEqual(result["distance"], 0.25)
        self.assertEqual(result["bm25_score"], 8.75)

    def test_respects_top_k_even_if_ranked_search_returns_more_results(self) -> None:
        with patch(
            "app.rag.retriever.ranked_hybrid_search",
            return_value=self.ranked_results,
        ):
            documents = retrieve_documents("database errors", top_k=1)

        self.assertEqual(len(documents), 1)

    def test_empty_ranked_results_return_an_empty_list(self) -> None:
        with patch(
            "app.rag.retriever.ranked_hybrid_search",
            return_value=[],
        ):
            self.assertEqual(retrieve_documents("database errors"), [])

    def test_rejects_empty_query_and_invalid_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            retrieve_documents(" ")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            retrieve_documents("database errors", top_k=0)


if __name__ == "__main__":
    unittest.main()
