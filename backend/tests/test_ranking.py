"""Tests for Reciprocal Rank Fusion and hybrid ranking orchestration."""

import unittest
from unittest.mock import patch

from app.rag.ranking import (
    RRF_K,
    ranked_hybrid_search,
    reciprocal_rank_fusion,
)


class ReciprocalRankFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.semantic_results = [
            {
                "chunk_id": "chunk-A",
                "text": "Semantic text A",
                "metadata": {"incident_id": "INC-A"},
                "distance": 0.1,
            },
            {
                "chunk_id": "chunk-B",
                "text": "Semantic text B",
                "metadata": {"incident_id": "INC-B"},
                "distance": 0.2,
            },
            {
                "chunk_id": "chunk-C",
                "text": "Semantic text C",
                "metadata": {"incident_id": "INC-C"},
                "distance": 0.3,
            },
        ]
        self.bm25_results = [
            {
                "chunk_id": "chunk-B",
                "text": "BM25 text B",
                "metadata": {"incident_id": "INC-B"},
                "score": 8.0,
            },
            {
                "chunk_id": "chunk-A",
                "text": "BM25 text A",
                "metadata": {"incident_id": "INC-A"},
                "score": 7.0,
            },
            {
                "chunk_id": "chunk-D",
                "text": "BM25 text D",
                "metadata": {"incident_id": "INC-D"},
                "score": 6.0,
            },
        ]

    def test_calculates_single_document_rrf_using_one_based_rank(self) -> None:
        results = reciprocal_rank_fusion(
            [self.semantic_results[0]],
            [],
            top_k=1,
        )

        self.assertEqual(results[0]["rrf_score"], 1 / (RRF_K + 1))
        self.assertEqual(results[0]["semantic_rank"], 1)
        self.assertIsNone(results[0]["bm25_rank"])

    def test_duplicate_chunk_contributions_are_added(self) -> None:
        results = reciprocal_rank_fusion(
            self.semantic_results,
            self.bm25_results,
            top_k=10,
        )
        by_id = {result["chunk_id"]: result for result in results}

        self.assertAlmostEqual(
            by_id["chunk-A"]["rrf_score"],
            1 / (RRF_K + 1) + 1 / (RRF_K + 2),
        )
        self.assertAlmostEqual(
            by_id["chunk-B"]["rrf_score"],
            1 / (RRF_K + 2) + 1 / (RRF_K + 1),
        )
        self.assertEqual(by_id["chunk-A"]["semantic_rank"], 1)
        self.assertEqual(by_id["chunk-A"]["bm25_rank"], 2)
        self.assertEqual(by_id["chunk-B"]["semantic_rank"], 2)
        self.assertEqual(by_id["chunk-B"]["bm25_rank"], 1)
        self.assertEqual(len(results), 4)

    def test_single_list_results_get_only_its_contribution_and_none_rank(self) -> None:
        results = reciprocal_rank_fusion(
            self.semantic_results,
            self.bm25_results,
            top_k=10,
        )
        by_id = {result["chunk_id"]: result for result in results}

        self.assertEqual(by_id["chunk-C"]["rrf_score"], 1 / (RRF_K + 3))
        self.assertEqual(by_id["chunk-C"]["retrieval_sources"], ["semantic"])
        self.assertEqual(by_id["chunk-C"]["semantic_rank"], 3)
        self.assertIsNone(by_id["chunk-C"]["bm25_rank"])
        self.assertEqual(by_id["chunk-D"]["rrf_score"], 1 / (RRF_K + 3))
        self.assertEqual(by_id["chunk-D"]["retrieval_sources"], ["bm25"])
        self.assertIsNone(by_id["chunk-D"]["semantic_rank"])
        self.assertEqual(by_id["chunk-D"]["bm25_rank"], 3)

    def test_results_are_sorted_by_descending_rrf_score(self) -> None:
        results = reciprocal_rank_fusion(
            self.semantic_results,
            self.bm25_results,
            top_k=10,
        )
        scores = [result["rrf_score"] for result in results]

        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results[0]["chunk_id"], "chunk-A")

    def test_preserves_text_metadata_and_original_retrieval_scores(self) -> None:
        results = reciprocal_rank_fusion(
            self.semantic_results,
            self.bm25_results,
            top_k=10,
        )
        by_id = {result["chunk_id"]: result for result in results}

        self.assertEqual(by_id["chunk-A"]["text"], "Semantic text A")
        self.assertEqual(
            by_id["chunk-A"]["metadata"],
            {"incident_id": "INC-A"},
        )
        self.assertEqual(by_id["chunk-A"]["distance"], 0.1)
        self.assertEqual(by_id["chunk-A"]["score"], 7.0)
        self.assertEqual(by_id["chunk-D"]["score"], 6.0)
        self.assertNotIn("distance", by_id["chunk-D"])

    def test_respects_top_k_and_empty_lists(self) -> None:
        results = reciprocal_rank_fusion(
            self.semantic_results,
            self.bm25_results,
            top_k=2,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(
            reciprocal_rank_fusion(self.semantic_results, [], top_k=10)[-1][
                "chunk_id"
            ],
            "chunk-C",
        )
        self.assertEqual(
            reciprocal_rank_fusion([], self.bm25_results, top_k=10)[-1][
                "chunk_id"
            ],
            "chunk-D",
        )

    def test_ranked_search_calls_hybrid_and_fuses_its_result_lists(self) -> None:
        hybrid_results = {
            "query": "incident query",
            "semantic_results": self.semantic_results,
            "bm25_results": self.bm25_results,
            "candidates": [],
        }
        with patch(
            "app.rag.ranking.hybrid_search",
            return_value=hybrid_results,
        ) as hybrid:
            results = ranked_hybrid_search("incident query", top_k=3)

        hybrid.assert_called_once_with("incident query", top_k=3)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["chunk_id"], "chunk-A")

    def test_rejects_non_positive_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k"):
            reciprocal_rank_fusion([], [], top_k=0)
        with self.assertRaisesRegex(ValueError, "k must"):
            reciprocal_rank_fusion([], [], k=0)


if __name__ == "__main__":
    unittest.main()
