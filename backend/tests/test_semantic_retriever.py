"""Tests for semantic retrieval against an existing Chroma collection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_chroma import Chroma

from app.rag.embedding import EMBEDDING_MODEL
from app.rag.semantic_retriever import COLLECTION_NAME, semantic_search


class FakeEmbeddings:
    """Small deterministic query embedder that avoids loading the model."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.0, 0.0, 0.0]


class SemanticRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.database_directory = Path(self.temporary_directory.name) / "chroma"
        store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.database_directory),
            embedding_function=None,
        )
        try:
            store._collection.upsert(
                ids=["closest", "middle", "farthest"],
                documents=["Closest incident", "Middle incident", "Farthest incident"],
                metadatas=[
                    {"incident_id": "INC-1"},
                    {"incident_id": "INC-2"},
                    {"incident_id": "INC-3"},
                ],
                embeddings=[
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                ],
            )
        finally:
            store._client.close()

    def search(self, query: str = "database latency", top_k: int = 5):
        fake_embeddings = FakeEmbeddings()
        with (
            patch("app.rag.semantic_retriever.DATABASE_DIRECTORY", self.database_directory),
            patch(
                "app.rag.semantic_retriever.HuggingFaceEmbeddings",
                return_value=fake_embeddings,
            ) as embedding_factory,
        ):
            results = semantic_search(query, top_k)
        return results, fake_embeddings, embedding_factory

    def test_embeds_only_the_incoming_query_with_the_existing_model(self) -> None:
        _, fake_embeddings, embedding_factory = self.search("payment latency")

        self.assertEqual(fake_embeddings.queries, ["payment latency"])
        embedding_factory.assert_called_once_with(
            model=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

    def test_returns_requested_number_of_results_with_result_fields(self) -> None:
        results, _, _ = self.search(top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            set(results[0]),
            {"chunk_id", "text", "metadata", "distance"},
        )
        self.assertEqual(results[0]["chunk_id"], "closest")
        self.assertEqual(results[0]["text"], "Closest incident")
        self.assertEqual(results[0]["metadata"], {"incident_id": "INC-1"})
        self.assertIsInstance(results[0]["distance"], float)

    def test_results_are_sorted_by_ascending_raw_distance(self) -> None:
        results, _, _ = self.search(top_k=3)

        self.assertEqual(
            [result["chunk_id"] for result in results],
            ["closest", "middle", "farthest"],
        )
        distances = [result["distance"] for result in results]
        self.assertEqual(distances, sorted(distances))

    def test_reuses_the_existing_collection_without_changing_its_count(self) -> None:
        before = self.collection_count()
        results, _, _ = self.search(top_k=1)
        after = self.collection_count()

        self.assertEqual(len(results), 1)
        self.assertEqual(before, 3)
        self.assertEqual(after, before)

    def test_rejects_empty_queries_and_non_positive_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            semantic_search("   ")
        with self.assertRaisesRegex(ValueError, "top_k"):
            semantic_search("database error", top_k=0)

    def collection_count(self) -> int:
        store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.database_directory),
            embedding_function=None,
        )
        try:
            return store._collection.count()
        finally:
            store._client.close()


if __name__ == "__main__":
    unittest.main()
