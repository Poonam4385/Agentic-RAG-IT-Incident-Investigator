"""Retrieve similar incident chunks from the persistent Chroma collection."""

from __future__ import annotations

import json
from typing import Any

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.rag.embedding import EMBEDDING_MODEL
from app.rag.vector_store import COLLECTION_NAME, DATABASE_DIRECTORY

QUERY_EXAMPLE = (
    "Payment API is experiencing high latency and database connection errors"
)


def semantic_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Embed a query and return the closest stored chunks with raw distances."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    embeddings = HuggingFaceEmbeddings(
        model=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    query_embedding = embeddings.embed_query(query.strip())
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_DIRECTORY),
        embedding_function=None,
    )

    try:
        matches = vector_store._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    finally:
        vector_store._client.close()

    results = [
        {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata,
            "distance": float(distance),
        }
        for chunk_id, text, metadata, distance in zip(
            matches["ids"][0],
            matches["documents"][0],
            matches["metadatas"][0],
            matches["distances"][0],
        )
    ]
    return sorted(results, key=lambda result: result["distance"])


def main() -> int:
    """Run a sample search against the existing persistent collection."""
    results = semantic_search(QUERY_EXAMPLE, top_k=5)
    print(f"Query: {QUERY_EXAMPLE}")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
