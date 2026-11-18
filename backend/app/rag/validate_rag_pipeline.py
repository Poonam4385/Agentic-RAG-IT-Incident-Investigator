"""Validate each stage of the existing incident RAG pipeline."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from dotenv import dotenv_values
from langchain_chroma import Chroma

from app.rag import rag_chain
from app.rag.bm25_retriever import bm25_search
from app.rag.hybrid_retriever import hybrid_search
from app.rag.ranking import reciprocal_rank_fusion
from app.rag.retriever import retrieve_documents
from app.rag.semantic_retriever import semantic_search
from app.rag.vector_store import COLLECTION_NAME, DATABASE_DIRECTORY

QUERY = (
    "Payment API is experiencing high latency, database connection errors, "
    "and increased request failures. Investigate similar historical incidents "
    "and suggest the probable root cause and corrective actions."
)
TOP_K = 5
ENV_FILE = DATABASE_DIRECTORY.parents[2] / ".env"


def _safe_error(error: Exception, api_key: str | None) -> str:
    message = str(error)
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(bearer\s+)[A-Za-z0-9._\-]+",
        r"\1[REDACTED]",
        message,
    )
    return re.sub(r"\bnvapi-[A-Za-z0-9_-]+\b", "[REDACTED]", message)


def get_collection_count() -> int:
    """Read the existing collection size without changing stored data."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_DIRECTORY),
        embedding_function=None,
    )
    try:
        return store._collection.count()
    finally:
        store._client.close()


def _valid_results(results: list[dict[str, Any]], score_field: str) -> bool:
    return bool(results) and all(
        isinstance(result.get("chunk_id"), str)
        and bool(result["chunk_id"])
        and isinstance(result.get("text"), str)
        and isinstance(result.get("metadata"), dict)
        and score_field in result
        for result in results
    )


def _check_answer(query: str, result: dict[str, Any], llm_context: str) -> dict[str, bool]:
    answer = str(result.get("answer", ""))
    documents = result.get("retrieved_documents", [])
    source_ids = [
        identifier
        for source in result.get("sources", [])
        for identifier in (source.get("chunk_id"), source.get("incident_id"))
        if identifier
    ]
    cited_source = any(identifier in answer for identifier in source_ids)
    context_in_prompt = bool(llm_context) and query in llm_context
    if documents:
        context_in_prompt = context_in_prompt and all(
            document.get("chunk_id") in llm_context
            and document.get("text") in llm_context
            for document in documents
        )
    lower_answer = answer.casefold()
    return {
        "mentions_query_symptoms": any(
            symptom in lower_answer
            for symptom in ("latency", "database", "connection", "request", "failure")
        ),
        "discusses_possible_cause": any(
            term in lower_answer
            for term in ("cause", "because", "likely", "possible", "may be")
        ),
        "offers_corrective_action": any(
            term in lower_answer
            for term in ("recommend", "should", "check", "review", "validate", "action")
        ),
        "distinguishes_uncertainty": any(
            term in lower_answer
            for term in ("possible", "may be", "could be", "historical", "not proof")
        ),
        "references_retrieved_sources": cited_source,
        "llm_prompt_contains_query_and_retrieved_context": context_in_prompt,
    }


def run_validation(query: str = QUERY) -> dict[str, Any]:
    """Run actual retrieval stages and one live answer_question request."""
    report: dict[str, Any] = {
        "query": query,
        "stages": {},
        "errors": {},
    }
    file_config = dotenv_values(ENV_FILE) if ENV_FILE.is_file() else {}
    api_key = os.environ.get("NVIDIA_API_KEY") or file_config.get("NVIDIA_API_KEY")

    try:
        count = get_collection_count()
        report["collection_count"] = count
        report["stages"]["ChromaDB connection"] = count >= 0
        report["stages"]["Collection validation"] = count > 0
    except Exception as error:
        report["stages"]["ChromaDB connection"] = False
        report["stages"]["Collection validation"] = False
        report["errors"]["ChromaDB"] = _safe_error(error, api_key)
        count = 0

    semantic_results: list[dict[str, Any]] = []
    try:
        semantic_results = semantic_search(query, top_k=TOP_K)
        report["semantic_results"] = semantic_results
        report["stages"]["Semantic retrieval"] = _valid_results(
            semantic_results, "distance"
        )
        report["semantic_result_count"] = len(semantic_results)
    except Exception as error:
        report["stages"]["Semantic retrieval"] = False
        report["semantic_result_count"] = 0
        report["errors"]["Semantic retrieval"] = _safe_error(error, api_key)

    bm25_results: list[dict[str, Any]] = []
    try:
        bm25_results = bm25_search(query, top_k=TOP_K)
        report["bm25_results"] = bm25_results
        report["stages"]["BM25 retrieval"] = _valid_results(bm25_results, "score")
        report["bm25_result_count"] = len(bm25_results)
    except Exception as error:
        report["stages"]["BM25 retrieval"] = False
        report["bm25_result_count"] = 0
        report["errors"]["BM25 retrieval"] = _safe_error(error, api_key)

    fused_results: list[dict[str, Any]] = []
    try:
        hybrid_results = hybrid_search(query, top_k=TOP_K)
        report["hybrid_results"] = hybrid_results
        report["stages"]["Hybrid search"] = (
            _valid_results(hybrid_results["semantic_results"], "distance")
            and _valid_results(hybrid_results["bm25_results"], "score")
        )
        all_fused_results = reciprocal_rank_fusion(
            hybrid_results["semantic_results"],
            hybrid_results["bm25_results"],
            top_k=max(
                1,
                len(hybrid_results["semantic_results"])
                + len(hybrid_results["bm25_results"]),
            ),
        )
        semantic_ids = {
            result["chunk_id"] for result in hybrid_results["semantic_results"]
        }
        bm25_ids = {result["chunk_id"] for result in hybrid_results["bm25_results"]}
        unique_ids = semantic_ids | bm25_ids
        report["fused_results"] = all_fused_results
        report["fused_result_count"] = len(all_fused_results)
        report["overlap_chunk_count"] = len(semantic_ids & bm25_ids)
        report["duplicate_chunks_merged"] = (
            len(unique_ids) == len(all_fused_results)
            and len({result["chunk_id"] for result in all_fused_results})
            == len(all_fused_results)
        )
        report["stages"]["RRF ranking"] = (
            bool(all_fused_results) and report["duplicate_chunks_merged"]
        )
    except Exception as error:
        report["stages"]["Hybrid search"] = False
        report["stages"]["RRF ranking"] = False
        report["fused_result_count"] = 0
        report["errors"]["Hybrid search / RRF"] = _safe_error(error, api_key)

    try:
        integrated_results = retrieve_documents(query, top_k=TOP_K)
        report["retrieved_documents"] = integrated_results
        report["stages"]["Retriever integration"] = bool(integrated_results) and all(
            all(field in result for field in (
                "chunk_id",
                "text",
                "metadata",
                "score",
                "rrf_score",
                "retrieval_method",
                "retrieval_sources",
            ))
            for result in integrated_results
        )
    except Exception as error:
        integrated_results = []
        report["retrieved_documents"] = []
        report["stages"]["Retriever integration"] = False
        report["errors"]["Retriever integration"] = _safe_error(error, api_key)

    captured_prompt: list[str] = []
    llm_time: list[float] = []
    original_model_factory = rag_chain._create_chat_model

    class RecordingChatModel:
        def __init__(self, model: Any) -> None:
            self.model = model

        def invoke(self, prompt: Any) -> Any:
            captured_prompt.append("\n".join(
                str(message.content) for message in prompt.to_messages()
            ))
            start = time.perf_counter()
            response = self.model.invoke(prompt)
            llm_time.append(time.perf_counter() - start)
            return response

    try:
        rag_chain._create_chat_model = lambda: RecordingChatModel(
            original_model_factory()
        )
        answer_result = rag_chain.answer_question(query, top_k=TOP_K)
        report["answer_result"] = answer_result
        report["llm_response_time_seconds"] = llm_time[0] if llm_time else None
        prompt_text = captured_prompt[0] if captured_prompt else ""
        report["answer_checks"] = _check_answer(query, answer_result, prompt_text)
        report["stages"]["NVIDIA live API call"] = bool(llm_time)
        report["stages"]["Final answer generation"] = bool(
            str(answer_result.get("answer", "")).strip()
            and answer_result.get("retrieved_documents")
        )
        report["stages"]["Source references"] = bool(
            answer_result.get("sources")
            and report["answer_checks"]["references_retrieved_sources"]
        )
        report["stages"]["LLM context validation"] = report["answer_checks"][
            "llm_prompt_contains_query_and_retrieved_context"
        ]
    except Exception as error:
        report["stages"]["NVIDIA live API call"] = False
        report["stages"]["Final answer generation"] = False
        report["stages"]["Source references"] = False
        report["stages"]["LLM context validation"] = False
        report["errors"]["NVIDIA RAG execution"] = _safe_error(error, api_key)
    finally:
        rag_chain._create_chat_model = original_model_factory

    try:
        report["collection_count_after"] = get_collection_count()
        report["stages"]["Collection unchanged"] = (
            count == report["collection_count_after"]
        )
    except Exception as error:
        report["stages"]["Collection unchanged"] = False
        report["errors"]["Post-run ChromaDB check"] = _safe_error(error, api_key)

    return report


def print_report(report: dict[str, Any]) -> None:
    """Print concise stage checks and actual retrieval results."""
    print(f"Query: {report['query']}")
    print("\nPipeline stages:")
    for stage, passed in report["stages"].items():
        print(f"{stage}: {'PASS' if passed else 'FAIL'}")

    print(f"\nChromaDB collection: {COLLECTION_NAME}")
    print(f"Stored documents: {report.get('collection_count', 0)}")
    print(f"Semantic results: {report.get('semantic_result_count', 0)}")
    for result in report.get("semantic_results", [])[:3]:
        print(f"  {result['chunk_id']} (distance={result['distance']:.6f})")
    print(f"BM25 results: {report.get('bm25_result_count', 0)}")
    for result in report.get("bm25_results", [])[:3]:
        print(f"  {result['chunk_id']} (score={result['score']:.6f})")
    print(
        f"Hybrid results: semantic={len(report.get('hybrid_results', {}).get('semantic_results', []))}, "
        f"BM25={len(report.get('hybrid_results', {}).get('bm25_results', []))}"
    )
    print(f"Unique fused results: {report.get('fused_result_count', 0)}")
    print(f"Overlapping chunks merged: {report.get('overlap_chunk_count', 0)}")
    for result in report.get("fused_results", [])[:5]:
        print(
            f"  {result['chunk_id']} (RRF={result['rrf_score']:.8f}, "
            f"sources={','.join(result['retrieval_sources'])})"
        )

    answer_result = report.get("answer_result")
    if answer_result:
        print(f"\nRetrieved documents: {len(answer_result['retrieved_documents'])}")
        print(f"Final answer:\n{answer_result['answer']}")
        print("Source references:")
        for source in answer_result["sources"]:
            print(
                f"  {source['chunk_id']}"
                + (f" ({source['incident_id']})" if source.get("incident_id") else "")
            )
        if report.get("llm_response_time_seconds") is not None:
            print(
                "NVIDIA response time: "
                f"{report['llm_response_time_seconds']:.2f} seconds"
            )
        print("Answer checks:")
        for check, passed in report.get("answer_checks", {}).items():
            print(f"  {check}: {'PASS' if passed else 'FAIL'}")

    for component, error in report.get("errors", {}).items():
        print(f"{component} error: {error}")

    complete = all(report["stages"].values())
    print(f"\nFinal verdict: {'COMPLETE' if complete else 'PARTIAL'}")


def main() -> int:
    report = run_validation()
    print_report(report)
    return 0 if all(report["stages"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
