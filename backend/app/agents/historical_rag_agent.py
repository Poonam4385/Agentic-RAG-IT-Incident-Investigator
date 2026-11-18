"""Historical incident retrieval specialist."""

import asyncio
import inspect
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from app.rag.rag_chain import answer_question
from app.schemas import Evidence

from app.agents._specialist_utils import (
    clean_external_data,
    evidence,
    execution_metadata,
    gap,
    observation,
)


class HistoricalRAGAgent:
    """Retrieve historical context without presenting it as current evidence."""

    name = "historical_rag"

    def __init__(
        self,
        answer_fn: Callable[..., dict[str, Any]] = answer_question,
        top_k: int = 5,
    ) -> None:
        self.answer_fn = answer_fn
        self.top_k = top_k

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        query = self._query(state)
        try:
            result = await asyncio.to_thread(
                self.answer_fn, query, top_k=self.top_k
            )
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, Mapping):
                raise TypeError("RAG response must be a mapping.")

            documents = result.get("retrieved_documents", [])
            if not isinstance(documents, list):
                raise TypeError("RAG retrieved_documents must be a list.")

            evidence_items = [
                self._evidence_from_document(document, index)
                for index, document in enumerate(documents)
                if isinstance(document, Mapping)
            ]
            matches = [
                clean_external_data(dict(document))
                for document in documents
                if isinstance(document, Mapping)
            ]
            warnings: list[str] = []
            gaps = []
            if not evidence_items:
                warnings.append("Historical RAG retrieval returned no evidence.")
                gaps.append(
                    gap(
                        self.name,
                        "no-evidence",
                        "No historical incident documents were retrieved.",
                        "historical_rag",
                    )
                )
                description = "No historical incident documents were retrieved."
            else:
                summary = result.get("answer")
                description = (
                    f"Retrieved {len(evidence_items)} historical incident "
                    f"document(s)."
                )
                if isinstance(summary, str) and summary.strip():
                    description += f" RAG summary: {summary.strip()}"

            obs = observation(
                self.name,
                description,
                evidence_items,
                source_type="historical_rag",
                classification="historical",
            )
            return {
                "historical_evidence": evidence_items,
                "historical_incident_matches": matches,
                "rag_observations": [obs],
                "evidence_gaps": gaps,
                "warnings": warnings,
                "execution_metadata": {
                    self.name: execution_metadata(
                        status="completed" if evidence_items else "no_evidence",
                        started_at=started_at,
                        evidence_count=len(evidence_items),
                    )
                },
            }
        except Exception as exc:
            message = (
                f"Historical RAG retrieval failed ({exc.__class__.__name__})."
            )
            return {
                "evidence_gaps": [
                    gap(
                        self.name,
                        "retrieval-failed",
                        "Historical incident retrieval failed; historical context is unavailable.",
                        "historical_rag",
                    )
                ],
                "errors": [message],
                "execution_metadata": {
                    self.name: execution_metadata(
                        status="failed",
                        started_at=started_at,
                        evidence_count=0,
                        error=message,
                    )
                },
            }

    @staticmethod
    def _query(state: Mapping[str, Any]) -> str:
        parts = [str(state.get("incident_description", "")).strip()]
        for label, key in (
            ("service", "affected_service"),
            ("environment", "environment"),
            ("severity", "severity"),
        ):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(f"{label}: {value.strip()}")
        return " | ".join(part for part in parts if part)

    @staticmethod
    def _evidence_from_document(
        document: Mapping[str, Any], index: int
    ) -> Evidence:
        metadata = document.get("metadata")
        metadata = clean_external_data(metadata) if isinstance(metadata, Mapping) else {}
        text = document.get("text") or document.get("page_content") or ""
        if not isinstance(text, str) or not text.strip():
            text = "Historical retrieval returned a document without text."
        reference = (
            document.get("chunk_id")
            or metadata.get("chunk_id")
            or metadata.get("incident_id")
            or {"document_index": index, "metadata": metadata, "text": text}
        )
        observed_at = next(
            (
                metadata[key]
                for key in ("observed_at", "timestamp", "created_at", "incident_time")
                if metadata.get(key) is not None
            ),
            None,
        )
        service = metadata.get("service") or metadata.get("affected_service")
        severity = metadata.get("severity")
        return evidence(
            source_type="historical_rag",
            source_name="Historical incident retrieval",
            description=text.strip(),
            reference=reference,
            service=service if isinstance(service, str) else None,
            severity=severity if isinstance(severity, str) else None,
            observed_at=observed_at,
            metadata=metadata,
        )
