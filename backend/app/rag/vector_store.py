"""Store pre-generated incident embeddings in a persistent Chroma collection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from langchain_chroma import Chroma

BACKEND_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = BACKEND_ROOT / "data" / "processed" / "embeddings.jsonl"
DATABASE_DIRECTORY = BACKEND_ROOT / "data" / "vector_db" / "chroma"
COLLECTION_NAME = "historical_incidents"
BATCH_SIZE = 100


class EmbeddingRecord(TypedDict):
    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]
    embedding: list[float]


def store_embeddings(
    input_file: Path = INPUT_FILE,
    database_directory: Path = DATABASE_DIRECTORY,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Upsert embedding JSONL records in batches without recomputing vectors."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=str(database_directory),
        embedding_function=None,
    )
    stored_count = 0
    batch: list[EmbeddingRecord] = []

    def insert_batch(records: list[EmbeddingRecord]) -> None:
        # langchain-chroma has no public add_embeddings method in its current API.
        vector_store._collection.upsert(
            embeddings=[record["embedding"] for record in records],
            documents=[record["text"] for record in records],
            metadatas=[record["metadata"] for record in records],
            ids=[record["chunk_id"] for record in records],
        )

    try:
        with input_file.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                batch.append(json.loads(line))
                if len(batch) == batch_size:
                    insert_batch(batch)
                    stored_count += len(batch)
                    batch = []

        if batch:
            insert_batch(batch)
            stored_count += len(batch)
    finally:
        vector_store._client.close()

    return stored_count


def main() -> int:
    """Store the default embeddings file and report the collection location."""
    stored_count = store_embeddings()
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Vectors inserted: {stored_count}")
    print(f"Database directory: {DATABASE_DIRECTORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())