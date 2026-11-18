"""Keyword retrieval over the existing incident chunk JSONL file."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

BACKEND_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = BACKEND_ROOT / "data" / "processed" / "cleaned_documents_chunks.jsonl"
QUERY_EXAMPLE = "Payment API database connection errors and high latency"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Keep technical identifiers such as HTTP_503 and payment-api intact."""
    return TOKEN_PATTERN.findall(text.casefold())


def load_chunk_documents(input_file: Path = CHUNKS_FILE) -> list[Document]:
    """Read existing chunk JSONL records as LangChain Documents."""
    documents = []
    with input_file.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            chunk = json.loads(line)
            metadata = dict(chunk["metadata"])
            metadata["chunk_id"] = chunk["chunk_id"]
            documents.append(
                Document(page_content=chunk["text"], metadata=metadata)
            )
    return documents


def build_bm25_retriever(documents: list[Document]) -> BM25Retriever:
    """Create a LangChain BM25 retriever with consistent tokenization."""
    return BM25Retriever.from_documents(
        documents,
        preprocess_func=tokenize,
    )


@lru_cache(maxsize=1)
def _default_retriever() -> BM25Retriever:
    return build_bm25_retriever(load_chunk_documents())


def bm25_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return top keyword matches with their raw BM25 relevance scores."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    retriever = _default_retriever()
    query_tokens = retriever.preprocess_func(query.strip())
    if not query_tokens:
        raise ValueError("query must contain searchable terms")

    scores = retriever.vectorizer.get_scores(query_tokens)
    ranked_documents = sorted(
        zip(retriever.docs, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_k]

    return [
        {
            "chunk_id": document.metadata["chunk_id"],
            "text": document.page_content,
            "metadata": document.metadata,
            "score": float(score),
        }
        for document, score in ranked_documents
    ]


def main() -> int:
    """Print five BM25 matches for a sample incident query."""
    results = bm25_search(QUERY_EXAMPLE, top_k=5)
    print(f"Query: {QUERY_EXAMPLE}")
    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"BM25 score: {result['score']:.4f}")
        print(f"Text: {result['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
