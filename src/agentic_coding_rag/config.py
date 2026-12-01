"""Load local configuration without exposing secrets in source code."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
CHAT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
JUDGE_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DOCS_PATH = Path(os.getenv("DOCS_PATH", "")).expanduser()
CODE_WORKSPACE = PROJECT_ROOT / "agent_workspace"
# Resolve relative database paths from the project root, not PyCharm's working directory.
configured_chroma_path = Path(
    os.getenv("CHROMA_PATH", "chroma_db")
).expanduser()

CHROMA_PATH = (
    configured_chroma_path
    if configured_chroma_path.is_absolute()
    else PROJECT_ROOT / configured_chroma_path
)
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "python_314_docs")
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"

MIN_RETRIEVAL_SCORE = 0.40

# Only manually reviewed documentation hosts may be used for web search.
OFFICIAL_DOC_DOMAINS = frozenset(
    {
        "docs.python.org",
        "requests.readthedocs.io",
        "www.python-httpx.org",
    }
)


def validate_ingestion_config() -> None:
    """Fail early with a useful message when required settings are absent."""
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is missing from the local .env file.")
    if not os.getenv("DOCS_PATH"):
        raise RuntimeError("DOCS_PATH is missing from the local .env file.")
    if not DOCS_PATH.is_dir():
        raise FileNotFoundError(f"Documentation directory does not exist: {DOCS_PATH}")
