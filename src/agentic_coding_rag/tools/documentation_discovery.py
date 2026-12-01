"""Discover and search documentation linked to a Python package."""

import os
from urllib.parse import quote, urlparse

import requests
from tavily import TavilyClient


PYPI_JSON_URL = "https://pypi.org/pypi/{package_name}/json"
GITHUB_REPOSITORY_API_URL = "https://api.github.com/repos/{owner}/{repository}"
REQUEST_TIMEOUT_SECONDS = 15


def _normalize_https_url(value: str | None) -> str | None:
    """Validate an HTTPS URL and normalize its host and trailing slash."""
    if not value:
        return None

    parsed = urlparse(value.strip())

    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or (parsed.port is not None and parsed.port != 443)
    ):
        return None

    path = parsed.path.rstrip("/") or "/"
    return f"https://{parsed.hostname.lower()}{path}"


def _get_github_repository_api_url(source_url: str | None) -> str | None:
    """Accept a direct GitHub repository URL and return its fixed API URL."""
    normalized_source = _normalize_https_url(source_url)
    if not normalized_source:
        return None

    parsed = urlparse(normalized_source)
    if parsed.hostname not in {"github.com", "www.github.com"}:
        return None

    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) != 2:
        return None

    owner, repository = parts
    if repository.endswith(".git"):
        repository = repository[:-4]

    if not owner or not repository:
        return None

    return GITHUB_REPOSITORY_API_URL.format(
        owner=quote(owner, safe=""),
        repository=quote(repository, safe=""),
    )


def _url_is_within_documentation_scope(
    candidate_url: str,
    documentation_url: str,
) -> bool:
    """Keep results on the verified documentation host and path."""
    normalized_candidate = _normalize_https_url(candidate_url)
    normalized_documentation = _normalize_https_url(documentation_url)

    if not normalized_candidate or not normalized_documentation:
        return False

    candidate = urlparse(normalized_candidate)
    documentation = urlparse(normalized_documentation)

    if candidate.hostname != documentation.hostname:
        return False

    base_path = documentation.path.rstrip("/")
    if not base_path:
        return True

    return (
        candidate.path == base_path
        or candidate.path.startswith(f"{base_path}/")
    )


def _unverified_result(package_name: str, reason: str) -> dict:
    """Build a consistent result when the documentation link cannot be verified."""
    return {
        "status": "unverified",
        "package_name": package_name,
        "docs_url": None,
        "verification_sources": [],
        "results": [],
        "message": reason,
    }

def _matching_documentation_scope(
    pypi_docs_url: str,
    repository_homepage: str | None,
) -> str | None:
    """Match related HTTPS URLs and return the narrower documentation path."""
    normalized_docs = _normalize_https_url(pypi_docs_url)
    normalized_homepage = _normalize_https_url(repository_homepage)

    if not normalized_docs or not normalized_homepage:
        return None

    docs = urlparse(normalized_docs)
    homepage = urlparse(normalized_homepage)

    if docs.hostname != homepage.hostname:
        return None

    docs_path = docs.path.rstrip("/")
    homepage_path = homepage.path.rstrip("/")

    if docs_path == homepage_path:
        return normalized_docs

    if docs_path == "":
        return normalized_homepage

    if homepage_path == "":
        return normalized_docs

    if homepage_path.startswith(f"{docs_path}/"):
        return normalized_homepage

    if docs_path.startswith(f"{homepage_path}/"):
        return normalized_docs

    return None



def search_package_docs(
    package_name: str,
    query: str,
    max_results: int = 5,
) -> dict:
    """Verify a package documentation URL through PyPI and GitHub, then search it."""
    clean_package_name = package_name.strip()
    clean_query = query.strip()

    if not clean_package_name:
        raise ValueError("Package name cannot be empty.")
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if not 1 <= max_results <= 5:
        raise ValueError("max_results must be between 1 and 5.")

    pypi_url = PYPI_JSON_URL.format(
        package_name=quote(clean_package_name, safe="")
    )

    try:
        pypi_response = requests.get(
            pypi_url,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if pypi_response.status_code == 404:
            return {
                "status": "not_found",
                "package_name": clean_package_name,
                "docs_url": None,
                "verification_sources": [],
                "results": [],
                "message": "No matching project was found on PyPI.",
            }
        pypi_response.raise_for_status()
        pypi_data = pypi_response.json()
    except requests.RequestException as error:
        return {
            "status": "error",
            "package_name": clean_package_name,
            "docs_url": None,
            "verification_sources": [],
            "results": [],
            "message": f"Could not retrieve the PyPI project record: {error}",
        }

    info = pypi_data.get("info") or {}
    project_urls = info.get("project_urls") or {}

    documentation_candidates = [
        value
        for label, value in project_urls.items()
        if "doc" in label.lower() and value
    ]
    source_candidates = [
        value
        for label, value in project_urls.items()
        if any(
            keyword in label.lower()
            for keyword in ("source", "repository", "github", "code")
        )
        and value
    ]

    if not documentation_candidates:
        return _unverified_result(
            clean_package_name,
            "The PyPI project record does not list a documentation URL.",
        )

    if not source_candidates:
        return _unverified_result(
            clean_package_name,
            "The PyPI project record does not list a source repository.",
        )

    source_api_url = _get_github_repository_api_url(source_candidates[0])
    if not source_api_url:
        return _unverified_result(
            clean_package_name,
            "The listed source repository is not a supported HTTPS GitHub URL.",
        )

    try:
        repository_response = requests.get(
            source_api_url,
            headers={"Accept": "application/vnd.github+json"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        repository_response.raise_for_status()
        repository_data = repository_response.json()
    except requests.RequestException as error:
        return _unverified_result(
            clean_package_name,
            f"Could not verify the listed GitHub repository: {error}",
        )

    canonical_repository = _normalize_https_url(
        repository_data.get("html_url")
    )
    listed_repository = _normalize_https_url(source_candidates[0])

    if not canonical_repository or canonical_repository != listed_repository:
        return _unverified_result(
            clean_package_name,
            "The GitHub API response does not match the repository listed on PyPI.",
        )



    repository_homepage = repository_data.get("homepage")

    matching_documentation_url = next(
        (
            matched_scope
            for candidate in documentation_candidates
            if (
            matched_scope := _matching_documentation_scope(
                candidate,
                repository_homepage,
            )
        )
        ),
        None,
    )

    if not matching_documentation_url:
        return _unverified_result(
            clean_package_name,
            "The PyPI documentation URL does not match the GitHub repository homepage.",
        )

    documentation_host = urlparse(matching_documentation_url).hostname
    if not documentation_host:
        return _unverified_result(
            clean_package_name,
            "The verified documentation URL has no valid host.",
        )

    try:
        tavily_api_key = os.getenv("TAVILY_API_KEY")
        if not tavily_api_key:
            return {
                "status": "error",
                "package_name": clean_package_name,
                "docs_url": matching_documentation_url,
                "verification_sources": [pypi_url, source_api_url],
                "results": [],
                "message": "TAVILY_API_KEY is missing.",
            }

        client = TavilyClient(api_key=tavily_api_key)
        response = client.search(
            query=clean_query,
            search_depth="basic",
            max_results=max_results,
            include_domains=[documentation_host],
            include_domains_mode="restrict",
            include_answer=False,
            language="en",
            filter_by_language=True,
        )
    except Exception as error:
        return {
            "status": "search_error",
            "package_name": clean_package_name,
            "docs_url": matching_documentation_url,
            "verification_sources": [pypi_url, source_api_url],
            "results": [],
            "message": f"Could not search the verified documentation: {error}",
        }

    results = []
    for item in response.get("results", []):
        result_url = item.get("url", "")
        if not _url_is_within_documentation_scope(
            result_url,
            matching_documentation_url,
        ):
            continue

        results.append(
            {
                "title": item.get("title", ""),
                "url": result_url,
                "content": item.get("content", ""),
            }
        )

    return {
        "status": "verified",
        "package_name": clean_package_name,
        "docs_url": matching_documentation_url,
        "verification_sources": [pypi_url, source_api_url],
        "results": results,
        "message": (
            "Documentation URL matched the PyPI project record and "
            "the linked GitHub repository homepage."
        ),
    }