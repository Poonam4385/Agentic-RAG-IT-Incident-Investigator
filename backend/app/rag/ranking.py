"""Fuse semantic and BM25 rankings using Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

from app.rag.hybrid_retriever import QUERY_EXAMPLE, hybrid_search

RRF_K = 60


def reciprocal_rank_fusion(
    semantic_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    top_k: int = 5,
    k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Fuse ranked lists using 1 / (k + one-based rank) contributions."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    fused: dict[str, dict[str, Any]] = {}
    for source, results in (
        ("semantic", semantic_results),
        ("bm25", bm25_results),
    ):
        rank_field = f"{source}_rank"
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                    "semantic_rank": None,
                    "bm25_rank": None,
                }

            fused_result = fused[chunk_id]
            fused_result["rrf_score"] += 1 / (k + rank)
            fused_result[rank_field] = rank
            if source not in fused_result["retrieval_sources"]:
                fused_result["retrieval_sources"].append(source)

            if source == "semantic" and "distance" in result:
                fused_result["distance"] = result["distance"]
            elif source == "bm25" and "score" in result:
                fused_result["score"] = result["score"]

    ranked_results = sorted(
        fused.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )
    return ranked_results[:top_k]


def ranked_hybrid_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve both lists and return their RRF-ranked unique chunks."""
    hybrid_results = hybrid_search(query, top_k=top_k)
    return reciprocal_rank_fusion(
        hybrid_results["semantic_results"],
        hybrid_results["bm25_results"],
        top_k=top_k,
    )


def main() -> int:
    """Print RRF-ranked results for the sample incident query."""
    results = ranked_hybrid_search(QUERY_EXAMPLE, top_k=5)
    print(f"Query: {QUERY_EXAMPLE}")
    for rank, result in enumerate(results, start=1):
        print(f"\nFinal rank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"RRF score: {result['rrf_score']:.8f}")
        print(f"Semantic rank: {result['semantic_rank']}")
        print(f"BM25 rank: {result['bm25_rank']}")
        print(f"Retrieval sources: {', '.join(result['retrieval_sources'])}")
        print(f"Text: {result['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
