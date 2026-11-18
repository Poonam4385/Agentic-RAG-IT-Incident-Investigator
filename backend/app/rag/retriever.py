"""Common document retrieval interface for downstream RAG components."""

from __future__ import annotations

from typing import Any

from app.rag.ranking import QUERY_EXAMPLE, ranked_hybrid_search


def retrieve_documents(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return RRF-ranked documents in a consistent downstream format."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    ranked_results = ranked_hybrid_search(query, top_k=top_k)
    documents = []
    for result in ranked_results[:top_k]:
        document = dict(result)
        document["score"] = result["rrf_score"]
        document["retrieval_method"] = "hybrid_rrf"
        if "score" in result and "bm25_rank" in result:
            document["bm25_score"] = result["score"]
        documents.append(document)
    return documents


def main() -> int:
    """Print common-format documents for the sample incident query."""
    documents = retrieve_documents(QUERY_EXAMPLE, top_k=5)
    print(f"Query: {QUERY_EXAMPLE}")
    for rank, document in enumerate(documents, start=1):
        print(f"\nFinal rank: {rank}")
        print(f"Chunk ID: {document['chunk_id']}")
        print(f"RRF score: {document['score']:.8f}")
        print(f"Retrieval method: {document['retrieval_method']}")
        print(f"Semantic rank: {document['semantic_rank']}")
        print(f"BM25 rank: {document['bm25_rank']}")
        print(f"Text: {document['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())