"""Generate normalized LangChain embeddings for incident chunks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings

BACKEND_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = BACKEND_ROOT / "data" / "processed" / "cleaned_documents_chunks.jsonl"
OUTPUT_FILE = BACKEND_ROOT / "data" / "processed" / "embeddings.jsonl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
BATCH_SIZE = 32


def generate_embeddings(
    input_file: Path = INPUT_FILE,
    output_file: Path = OUTPUT_FILE,
    batch_size: int = BATCH_SIZE,
    embeddings: Any | None = None,
) -> int:
    """Embed chunk JSONL records in batches and preserve their original data."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    with input_file.open("r", encoding="utf-8") as source:
        chunks = [json.loads(line) for line in source if line.strip()]

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as destination:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = embeddings.embed_documents(
                [chunk["text"] for chunk in batch]
            )
            if len(vectors) != len(batch):
                raise ValueError("Embedding model returned an unexpected batch size")

            for chunk, vector in zip(batch, vectors):
                if len(vector) != EMBEDDING_DIMENSIONS:
                    raise ValueError(
                        f"Expected {EMBEDDING_DIMENSIONS} embedding values, "
                        f"received {len(vector)}"
                    )
                output_record = {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "embedding": [float(value) for value in vector],
                }
                destination.write(
                    json.dumps(output_record, ensure_ascii=False) + "\n"
                )

    return len(chunks)


def main() -> int:
    """Run the default embedding workflow and report its duration."""
    start_time = time.perf_counter()
    processed_chunks = generate_embeddings()
    elapsed_seconds = time.perf_counter() - start_time
    print(f"Processed chunks: {processed_chunks}")
    print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Execution time: {elapsed_seconds:.2f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
