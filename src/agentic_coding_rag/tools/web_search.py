import os
from dotenv import load_dotenv
from urllib.parse import urlparse
from tavily import TavilyClient
from agentic_coding_rag.config import OFFICIAL_DOC_DOMAINS


load_dotenv()

def search_official_docs(
    query: str,
    domains: list[str],
    max_results: int = 5,
) -> list[dict[str, str]]:
    """Search selected documentation domains and return cited results."""
    clean_query = query.strip()

    if not clean_query:
        raise ValueError("Search query cannot be empty.")

    if not domains:
        raise ValueError("At least one official documentation domain is required.")

    requested_domains = {
        domain.strip().lower()
        for domain in domains
        if domain.strip()
    }

    if not requested_domains:
        raise ValueError("At least one documentation domain is required.")

    unapproved_domains = requested_domains - OFFICIAL_DOC_DOMAINS
    if unapproved_domains:
        raise ValueError(
            "Unapproved documentation domain(s): "
            f"{', '.join(sorted(unapproved_domains))}. "
            "Add a verified official host to OFFICIAL_DOC_DOMAINS first."
        )

    domains = sorted(requested_domains)

    if not 1 <= max_results <= 5:
        raise ValueError("max_results must be between 1 and 5.")

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(
        query=clean_query,
        search_depth="basic",
        max_results=max_results,
        include_domains=domains,
        include_domains_mode="restrict",
        include_answer=False,
        language="en",
        filter_by_language=True,
    )

    results = []

    for item in response.get("results", []):
        url = item.get("url", "")
        hostname = urlparse(url).hostname or ""

        # Accept only the exact documentation host registered in the allowlist.
        is_allowed_domain = hostname.lower() in domains

        if not is_allowed_domain:
            continue

        if hostname == "docs.python.org":
            path_parts = urlparse(url).path.strip("/").split("/")
            if not path_parts or not path_parts[0].startswith("3"):
                continue

        results.append(
            {
                "title": item.get("title", ""),
                "url": url,
                "content": item.get("content", ""),
            }
        )

    return results


if __name__ == "__main__":
    matches = search_official_docs(
        query="Python 3.14 pathlib Path.exists official documentation",
        domains=["docs.python.org"],
        max_results=3,
    )

    for match in matches:
        print(f"\nTitle: {match['title']}")
        print(f"URL: {match['url']}")
        print(f"Excerpt: {match['content'][:500]}")