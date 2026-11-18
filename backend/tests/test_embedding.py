"""Tests for JSONL chunk embedding generation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.rag.embedding import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    generate_embeddings,
)


class FakeEmbeddings:
    """Embedding test double that avoids loading or downloading a model."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [
            [
                float(index) / EMBEDDING_DIMENSIONS
            ] * EMBEDDING_DIMENSIONS
            for index, _ in enumerate(texts)
        ]


class EmbeddingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.input_file = self.root / "chunks.jsonl"
        self.output_file = self.root / "output" / "embeddings.jsonl"

    def write_chunks(self, chunks: list[dict[str, object]]) -> None:
        with self.input_file.open("w", encoding="utf-8") as output:
            for chunk in chunks:
                output.write(json.dumps(chunk) + "\n")

    def test_writes_embeddings_and_preserves_chunk_fields_in_batches(self) -> None:
        chunks = [
            {
                "chunk_id": f"INC-{index}_chunk_000",
                "text": f"Incident text {index}",
                "metadata": {"incident_id": f"INC-{index}", "chunk_index": 0},
            }
            for index in range(3)
        ]
        self.write_chunks(chunks)
        embeddings = FakeEmbeddings()

        processed = generate_embeddings(
            self.input_file,
            self.output_file,
            batch_size=2,
            embeddings=embeddings,
        )

        self.assertEqual(processed, len(chunks))
        self.assertEqual([len(batch) for batch in embeddings.batches], [2, 1])
        output_records = [
            json.loads(line)
            for line in self.output_file.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(output_records), len(chunks))
        for original, output in zip(chunks, output_records):
            self.assertEqual(output["chunk_id"], original["chunk_id"])
            self.assertEqual(output["text"], original["text"])
            self.assertEqual(output["metadata"], original["metadata"])
            self.assertEqual(len(output["embedding"]), EMBEDDING_DIMENSIONS)
            self.assertTrue(all(isinstance(value, float) for value in output["embedding"]))

    def test_loads_langchain_huggingface_model_once_with_normalization(self) -> None:
        self.write_chunks(
            [{"chunk_id": "INC-1_chunk_000", "text": "Text", "metadata": {}}]
        )
        fake_embeddings = FakeEmbeddings()
        with patch(
            "app.rag.embedding.HuggingFaceEmbeddings",
            return_value=fake_embeddings,
        ) as embedding_class:
            processed = generate_embeddings(self.input_file, self.output_file)

        self.assertEqual(processed, 1)
        embedding_class.assert_called_once_with(
            model=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

    def test_rejects_non_positive_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            generate_embeddings(
                self.input_file,
                self.output_file,
                batch_size=0,
                embeddings=FakeEmbeddings(),
            )

    def test_rejects_unexpected_embedding_dimension(self) -> None:
        self.write_chunks(
            [{"chunk_id": "INC-1_chunk_000", "text": "Text", "metadata": {}}]
        )

        class WrongDimensionEmbeddings:
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] * 3 for _ in texts]

        with self.assertRaisesRegex(ValueError, "Expected 384"):
            generate_embeddings(
                self.input_file,
                self.output_file,
                embeddings=WrongDimensionEmbeddings(),
            )


if __name__ == "__main__":
    unittest.main()
