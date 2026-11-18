"""Collect semantic and BM25 retrieval results without fusing their rankings."""

from __future__ import annotations

import json
from typing import Any

from app.rag.bm25_retriever import bm25_search
from app.rag.semantic_retriever import semantic_search

QUERY_EXAMPLE = "Payment API database connection errors and high latency"


def hybrid_search(query: str, top_k: int = 5) -> dict[str, Any]:
    """Run both retrievers and preserve their independent results and scores."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    semantic_results = [
        {**result, "retrieval_method": "semantic"}
        for result in semantic_search(query, top_k=top_k)
    ]
    bm25_results = [
        {**result, "retrieval_method": "bm25"}
        for result in bm25_search(query, top_k=top_k)
    ]

    return {
        "query": query,
        "semantic_results": semantic_results,
        "bm25_results": bm25_results,
        "candidates": semantic_results + bm25_results,
    }


def main() -> int:
    """Print independent semantic and BM25 results for a sample query."""
    results = hybrid_search(QUERY_EXAMPLE, top_k=5)
    print(f"Query: {results['query']}")
    print("Semantic retrieval results (ascending L2 distance):")
    print(json.dumps(results["semantic_results"], ensure_ascii=False, indent=2))
    print("BM25 retrieval results (descending relevance score):")
    print(json.dumps(results["bm25_results"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
