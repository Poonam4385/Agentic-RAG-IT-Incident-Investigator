"""Tests for storing existing vectors in persistent Chroma collections."""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_chroma import Chroma

from app.rag.vector_store import COLLECTION_NAME, store_embeddings


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.input_file = self.root / "embeddings.jsonl"
        self.database_directory = self.root / "chroma"
        self.records = [
            {
                "chunk_id": f"INC-{index}_chunk_000",
                "text": f"Incident text {index}",
                "metadata": {"incident_id": f"INC-{index}", "chunk_index": 0},
                "embedding": [float(index), 0.5, 0.25],
            }
            for index in range(2)
        ]
        with self.input_file.open("w", encoding="utf-8") as output:
            for record in self.records:
                output.write(json.dumps(record) + "\n")

    def test_inserts_vectors_and_preserves_ids_and_metadata(self) -> None:
        stored_count = store_embeddings(
            self.input_file,
            self.database_directory,
            batch_size=1,
        )
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.database_directory),
            embedding_function=None,
        )
        try:
            stored = vector_store.get()
        finally:
            vector_store._client.close()

        self.assertEqual(stored_count, len(self.records))
        self.assertEqual(len(stored["ids"]), len(self.records))
        self.assertEqual(set(stored["ids"]), {r["chunk_id"] for r in self.records})
        metadata_by_id = dict(zip(stored["ids"], stored["metadatas"]))
        for record in self.records:
            self.assertEqual(metadata_by_id[record["chunk_id"]], record["metadata"])

    def test_upserts_existing_ids_without_creating_duplicates(self) -> None:
        for _ in range(2):
            stored_count = store_embeddings(
                self.input_file,
                self.database_directory,
            )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.database_directory),
            embedding_function=None,
        )
        try:
            stored_ids = vector_store.get()["ids"]
        finally:
            vector_store._client.close()
        self.assertEqual(stored_count, len(self.records))
        self.assertEqual(len(stored_ids), len(self.records))

    def test_vectors_persist_when_collection_is_reopened(self) -> None:
        store_embeddings(self.input_file, self.database_directory)
        reopened = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.database_directory),
            embedding_function=None,
        )

        try:
            stored = reopened.get(
                include=["embeddings", "documents", "metadatas"]
            )
        finally:
            reopened._client.close()
        self.assertEqual(
            set(stored["ids"]),
            {record["chunk_id"] for record in self.records},
        )
        self.assertEqual(
            stored["documents"],
            [record["text"] for record in self.records],
        )
        self.assertEqual(
            [float(value) for value in stored["embeddings"][0]],
            self.records[0]["embedding"],
        )


if __name__ == "__main__":
    unittest.main()
