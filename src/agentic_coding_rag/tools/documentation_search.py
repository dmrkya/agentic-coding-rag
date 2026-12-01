"""Search indexed Python documentation using NVIDIA embeddings and ChromaDB."""

import chromadb

from agentic_coding_rag.config import CHROMA_PATH, COLLECTION_NAME, MIN_RETRIEVAL_SCORE
from agentic_coding_rag.embeddings import embed_texts
from agentic_coding_rag.state import RetrievedPassage


def search_documentation(
    query: str,
    limit: int = 5,
) -> list[RetrievedPassage]:
    """Find relevant documentation chunks and return their source metadata."""
    clean_query = query.strip()
    if not clean_query:
        return []

    if limit < 1:
        raise ValueError("limit must be at least 1.")

    # Load the already-indexed local Chroma collection.
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as error:
        raise RuntimeError(
            f"Could not open Chroma collection '{COLLECTION_NAME}'. "
            "Run the ingestion step first."
        ) from error

    record_count = collection.count()
    if record_count == 0:
        return []

    # Search queries must use the model's query input type.
    query_embedding = embed_texts(
        [clean_query],
        input_type="query",
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(limit, record_count),
        include=["documents", "metadatas", "distances"],
    )

    # Chroma groups results by query, so take the first result group.
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    passages = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        if not text:
            continue

        metadata = metadata or {}
        chunk_index = metadata.get("chunk_index")

        # The collection uses cosine distance; higher similarity is better.
        similarity = 1.0 - float(distance) if distance is not None else None

        if similarity is None or similarity < MIN_RETRIEVAL_SCORE:
            continue

        passages.append(
            RetrievedPassage(
                text=text,
                source=metadata.get("source", "unknown source"),
                section=(
                    f"Chunk {chunk_index + 1}"
                    if chunk_index is not None
                    else None
                ),
                score=similarity,
            )
        )

    return passages


# Keep this small interactive entry point for manually checking retrieval.
if __name__ == "__main__":
    question = input("Search Python docs: ").strip()
    matches = search_documentation(question)

    for number, passage in enumerate(matches, start=1):
        print(
            f"\n{number}. {passage.source} — {passage.section} "
            f"(similarity: {passage.score:.3f})"
        )
        print(passage.text[:600])