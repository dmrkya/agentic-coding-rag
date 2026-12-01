"""Small NVIDIA embedding API client shared by indexing and retrieval."""

from typing import Literal

import requests
import time
from agentic_coding_rag.config import EMBEDDING_MODEL, NVIDIA_API_KEY


EMBEDDINGS_URL = "https://integrate.api.nvidia.com/v1/embeddings"
InputType = Literal["passage", "query"]


def embed_texts(texts: list[str], input_type: InputType) -> list[list[float]]:
    """Embed a batch of text passages or search queries with NVIDIA NIM."""
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is missing from the local .env file.")
    if not texts:
        return []

    transient_status_codes = {500, 502, 503, 504}
    max_attempts = 3

    for attempt in range(max_attempts):
        response = requests.post(
            EMBEDDINGS_URL,
            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "input": texts,
                "model": EMBEDDING_MODEL,
                "input_type": input_type,
                "encoding_format": "float",
                "truncate": "END",
            },
            timeout=90,
        )

        # Retry temporary NVIDIA server errors twice, with a short delay.
        if (
                response.status_code in transient_status_codes
                and attempt < max_attempts - 1
        ):
            print(
                f"Temporary embedding API error {response.status_code}; "
                f"retrying ({attempt + 1}/{max_attempts - 1})."
            )
            time.sleep(2 ** attempt)
            continue

        if not response.ok:
            print(
                f"Embedding API error {response.status_code}: "
                f"{response.text[:1000]}"
            )

        response.raise_for_status()
        break
    payload = response.json()
    rows = sorted(payload["data"], key=lambda row: row["index"])
    return [row["embedding"] for row in rows]
