from unittest.mock import patch

from agentic_coding_rag import coding_agent
from agentic_coding_rag.tools import web_search


search_calls: list[dict] = []


class FailingTavilyClient:
    """Simulate a Tavily outage without making a real web request."""

    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **kwargs) -> dict:
        search_calls.append(kwargs)
        raise RuntimeError("Simulated Tavily outage")


def main() -> None:
    request = (
        "Use search_official_docs to find the official Python 3.14 "
        "documentation for pathlib.Path.exists(). If the search fails, "
        "say you could not verify the documentation. Do not invent or "
        "provide a source URL."
    )

    with patch.object(web_search, "TavilyClient", FailingTavilyClient):
        answer = coding_agent.run_coding_agent(request)

    print(f"\nWeb search attempts: {len(search_calls)}")
    print(f"Agent response:\n{answer}")

    assert 1 <= len(search_calls) <= 2, (
        f"Expected 1–2 web search attempts, got {len(search_calls)}."
    )
    assert "http://" not in answer and "https://" not in answer, (
        "The agent returned a URL even though the search failed."
    )

    print("\nPASS: Search failure was bounded and no source URL was invented.")


if __name__ == "__main__":
    main()