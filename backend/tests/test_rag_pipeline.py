"""Mocked end-to-end checks for the existing incident RAG pipeline."""

import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from app.rag.validate_rag_pipeline import get_collection_count, run_validation


class FakeChatModel:
    def __init__(self) -> None:
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(
            content=(
                "A possible cause is database connection failures. Historical "
                "source shared describes this symptom; corrective action should "
                "validate the connection pool."
            )
        )


class RagPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.semantic = [
            {
                "chunk_id": "shared",
                "text": "Database connections failed.",
                "metadata": {"incident_id": "INC-1"},
                "distance": 0.1,
            },
            {
                "chunk_id": "semantic-only",
                "text": "High latency was reported.",
                "metadata": {"incident_id": "INC-2"},
                "distance": 0.2,
            },
        ]
        self.bm25 = [
            {
                "chunk_id": "shared",
                "text": "Database connections failed.",
                "metadata": {"incident_id": "INC-1"},
                "score": 8.0,
            },
            {
                "chunk_id": "bm25-only",
                "text": "Requests returned errors.",
                "metadata": {"incident_id": "INC-3"},
                "score": 5.0,
            },
        ]
        self.documents = [
            {
                "chunk_id": "shared",
                "text": "Database connections failed.",
                "metadata": {"incident_id": "INC-1"},
                "score": 0.03,
                "rrf_score": 0.03,
                "retrieval_method": "hybrid_rrf",
                "retrieval_sources": ["semantic", "bm25"],
                "semantic_rank": 1,
                "bm25_rank": 1,
                "distance": 0.1,
                "bm25_score": 8.0,
            }
        ]
        self.hybrid = {
            "semantic_results": self.semantic,
            "bm25_results": self.bm25,
            "candidates": self.semantic + self.bm25,
        }
        self.chat_model = FakeChatModel()
        self.store = MagicMock()
        self.store._collection.count.return_value = 1836

    def run_mocked_validation(
        self,
        *,
        semantic=None,
        bm25=None,
        hybrid=None,
        documents=None,
        model_error: Exception | None = None,
    ):
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "app.rag.validate_rag_pipeline.Chroma",
                    return_value=self.store,
                )
            )
            stack.enter_context(
                patch(
                    "app.rag.validate_rag_pipeline.semantic_search",
                    return_value=self.semantic if semantic is None else semantic,
                )
            )
            stack.enter_context(
                patch(
                    "app.rag.validate_rag_pipeline.bm25_search",
                    return_value=self.bm25 if bm25 is None else bm25,
                )
            )
            stack.enter_context(
                patch(
                    "app.rag.validate_rag_pipeline.hybrid_search",
                    return_value=self.hybrid if hybrid is None else hybrid,
                )
            )
            stack.enter_context(
                patch(
                    "app.rag.validate_rag_pipeline.retrieve_documents",
                    return_value=self.documents if documents is None else documents,
                )
            )
            stack.enter_context(
                patch(
                    "app.rag.rag_chain.retrieve_documents",
                    return_value=self.documents if documents is None else documents,
                )
            )
            factory = stack.enter_context(
                patch("app.rag.rag_chain._create_chat_model")
            )
            if model_error is not None:
                factory.side_effect = model_error
            else:
                factory.return_value = self.chat_model
            return run_validation("database connection latency query")

    def test_collection_count_is_available(self) -> None:
        with patch(
            "app.rag.validate_rag_pipeline.Chroma",
            return_value=self.store,
        ):
            self.assertEqual(get_collection_count(), 1836)
        self.store._client.close.assert_called_once()

    def test_semantic_retrieval_returns_valid_results(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["Semantic retrieval"])
        self.assertEqual(report["semantic_result_count"], 2)

    def test_bm25_retrieval_returns_valid_results(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["BM25 retrieval"])
        self.assertEqual(report["bm25_result_count"], 2)

    def test_hybrid_retrieval_combines_both_lists(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["Hybrid search"])
        self.assertEqual(len(report["hybrid_results"]["semantic_results"]), 2)
        self.assertEqual(len(report["hybrid_results"]["bm25_results"]), 2)

    def test_rrf_merges_duplicate_chunk_ids(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["RRF ranking"])
        self.assertTrue(report["duplicate_chunks_merged"])
        self.assertEqual(report["overlap_chunk_count"], 1)
        self.assertEqual(report["fused_result_count"], 3)
        self.assertEqual(
            sum(result["chunk_id"] == "shared" for result in report["fused_results"]),
            1,
        )

    def test_retriever_returns_standardized_structure(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["Retriever integration"])
        required = {
            "chunk_id",
            "text",
            "metadata",
            "score",
            "rrf_score",
            "retrieval_method",
            "retrieval_sources",
        }
        self.assertTrue(required.issubset(report["retrieved_documents"][0]))

    def test_rag_chain_prompt_receives_retrieved_incident_context(self) -> None:
        self.run_mocked_validation()

        prompt = "\n".join(
            str(message.content)
            for message in self.chat_model.prompts[0].to_messages()
        )
        self.assertIn("Chunk ID: shared", prompt)
        self.assertIn("Incident ID: INC-1", prompt)
        self.assertIn("Database connections failed.", prompt)

    def test_rag_chain_returns_answer_and_source_references(self) -> None:
        report = self.run_mocked_validation()

        self.assertTrue(report["stages"]["Final answer generation"])
        self.assertTrue(report["stages"]["Source references"])
        self.assertEqual(report["answer_result"]["sources"][0]["chunk_id"], "shared")

    def test_empty_retrieval_returns_insufficient_evidence_without_llm(self) -> None:
        report = self.run_mocked_validation(
            semantic=[],
            bm25=[],
            hybrid={"semantic_results": [], "bm25_results": [], "candidates": []},
            documents=[],
        )

        self.assertIn("not enough", report["answer_result"]["answer"].lower())
        self.assertFalse(self.chat_model.prompts)
        self.assertNotIn("NVIDIA RAG execution", report["errors"])

    def test_nvidia_errors_do_not_create_a_fabricated_answer(self) -> None:
        report = self.run_mocked_validation(
            model_error=RuntimeError("NVIDIA request failed"),
        )

        self.assertFalse(report["stages"]["NVIDIA live API call"])
        self.assertFalse(report["stages"]["Final answer generation"])
        self.assertNotIn("answer_result", report)
        self.assertIn("NVIDIA request failed", report["errors"]["NVIDIA RAG execution"])


if __name__ == "__main__":
    unittest.main()
