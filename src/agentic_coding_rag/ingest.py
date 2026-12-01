"""Read Python documentation text files, chunk them, and store vectors."""

import hashlib
from pathlib import Path
from requests.exceptions import HTTPError

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_coding_rag.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    DOCS_PATH,
    validate_ingestion_config,
)
from agentic_coding_rag.embeddings import embed_texts


CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250
EMBEDDING_BATCH_SIZE = 32


def _read_text_files(source_dir: Path) -> list[tuple[str, str]]:
    """Return non-empty UTF-8 text files with paths relative to the corpus."""
    files: list[tuple[str, str]] = []
    for path in sorted(source_dir.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as error:
            print(f"Skipping unreadable file {path}: {error}")
            continue
        if text:
            files.append((path.relative_to(source_dir).as_posix(), text))
    return files


def _stable_id(source: str, chunk_index: int) -> str:
    identity = f"{source}\0{chunk_index}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()

def _embed_batch_with_isolation(batch, rejected_chunks):
    """Split batches after a 422 response to identify individually rejected chunks."""
    try:
        vectors = embed_texts(
            [record[1] for record in batch],
            input_type="passage",
        )
        return batch, vectors

    except HTTPError as error:
        # Re-raise API errors that are not caused by content safety screening.
        if error.response is None or error.response.status_code != 422:
            raise

        # Record the source and preview when only one chunk remains.
        if len(batch) == 1:
            _, text, metadata = batch[0]
            preview = text[:180].replace("\n", " ")
            rejected_chunks.append(
                (metadata["source"], metadata["chunk_index"], preview)
            )
            print(
                f"Rejected chunk: {metadata['source']} "
                f"(chunk {metadata['chunk_index']}): {preview!r}"
            )
            return [], []

        # If the batch request fails, split the batch in half and retry.
        midpoint = len(batch) // 2
        print(f"HTTP 422: Splitting the batch of {len(batch)} chunks and retrying.")

        left_records, left_vectors = _embed_batch_with_isolation(
            batch[:midpoint], rejected_chunks
        )
        right_records, right_vectors = _embed_batch_with_isolation(
            batch[midpoint:], rejected_chunks
        )

        return left_records + right_records, left_vectors + right_vectors


def ingest_sources() -> None:
    """Index every .txt file below DOCS_PATH into the persistent Chroma store."""
    validate_ingestion_config()
    source_files = _read_text_files(DOCS_PATH)
    if not source_files:
        raise RuntimeError(f"No non-empty .txt files found under {DOCS_PATH}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    records: list[tuple[str, str, dict[str, str | int]]] = []
    for relative_path, text in source_files:
        for chunk_index, chunk in enumerate(splitter.split_text(text)):
            if chunk.strip():
                records.append(
                    (
                        _stable_id(relative_path, chunk_index),
                        chunk,
                        {"source": relative_path, "chunk_index": chunk_index},
                    )
                )

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    total_batches = (len(records) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
    rejected_chunks = []

    for batch_number, start in enumerate(
            range(0, len(records), EMBEDDING_BATCH_SIZE), start=1
    ):
        batch = records[start: start + EMBEDDING_BATCH_SIZE]

        # Skip embedding chunks that are already stored from a previous successful run.
        existing = collection.get(
            ids=[record[0] for record in batch],
            include=["documents"],
        )
        stored_documents = dict(
            zip(existing["ids"], existing["documents"] or [])
        )
        pending_batch = [
            record for record in batch
            if stored_documents.get(record[0]) != record[1]
        ]

        if not pending_batch:
            print(f"Batch {batch_number}/{total_batches} is already stored.")
            continue

        accepted_batch, vectors = _embed_batch_with_isolation(
            pending_batch, rejected_chunks
        )

        if accepted_batch:
            collection.upsert(
                ids=[record[0] for record in accepted_batch],
                documents=[record[1] for record in accepted_batch],
                metadatas=[record[2] for record in accepted_batch],
                embeddings=vectors,
            )

        print(
            f"Batch {batch_number}/{total_batches}: "
            f"Stored {len(accepted_batch)} chunks."
        )

    if rejected_chunks:
        print(f"\nChunks rejected by content safety screening: {len(rejected_chunks)}")
        print("See above for the source files and chunk numbers.")


if __name__ == "__main__":
    ingest_sources()
