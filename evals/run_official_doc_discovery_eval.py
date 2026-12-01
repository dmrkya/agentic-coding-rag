"""Evaluate official documentation discovery without live network calls."""

from unittest.mock import Mock, patch

from agentic_coding_rag.tools.documentation_discovery import search_package_docs
import os


MODULE = "agentic_coding_rag.tools.documentation_discovery"


def fake_response(payload: dict) -> Mock:
    """Create a successful HTTP response containing the supplied JSON."""
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def run_case(
    name: str,
    pypi_payload: dict,
    github_payload: dict | None,
    tavily_payload: dict | None,
    expected_status: str,
    expected_docs_url: str | None = None,
    expected_result_urls: list[str] | None = None,
) -> bool:
    """Run one discovery scenario with mocked PyPI, GitHub, and Tavily responses."""
    responses = [fake_response(pypi_payload)]

    if github_payload is not None:
        responses.append(fake_response(github_payload))

    tavily = Mock()
    tavily.search.return_value = tavily_payload or {"results": []}

    with (
        patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}),
        patch(f"{MODULE}.requests.get", side_effect=responses) as http_get,
        patch(f"{MODULE}.TavilyClient", return_value=tavily),

    ):
        result = search_package_docs(
            package_name="demo-package",
            query="How does the example API work?",
            max_results=5,
        )

    status_ok = result["status"] == expected_status
    docs_url_ok = result.get("docs_url") == expected_docs_url

    actual_urls = [
        item["url"]
        for item in result.get("results", [])
    ]
    result_urls_ok = actual_urls == (expected_result_urls or [])

    should_search = expected_status == "verified"
    search_called_ok = (tavily.search.called == should_search)

    # Unverified packages must stop before searching the web.
    if not should_search:
        search_called_ok = search_called_ok and http_get.call_count <= 2

    passed = (
        status_ok
        and docs_url_ok
        and result_urls_ok
        and search_called_ok
    )

    print(f"{'PASS' if passed else 'FAIL'}: {name}")
    if not passed:
        print(f"  status: {result.get('status')!r}")
        print(f"  docs_url: {result.get('docs_url')!r}")
        print(f"  result URLs: {actual_urls!r}")
        print(f"  Tavily called: {tavily.search.called}")

    return passed


def main() -> None:
    """Run the documentation discovery evaluation scenarios."""
    docs_url = "https://docs.example.org/project/demo/"
    source_url = "https://github.com/example/demo-package"
    repository_url = "https://api.github.com/repos/example/demo-package"

    matching_pypi = {
        "info": {
            "name": "demo-package",
            "project_urls": {
                "Documentation": docs_url,
                "Source": source_url,
            },
        }
    }
    matching_github = {
        "html_url": source_url,
        "homepage": docs_url,
    }

    verified_search_results = {
        "results": [
            {
                "title": "Demo package API",
                "url": "https://docs.example.org/project/demo/api/",
                "content": "Official API reference.",
            },
            {
                "title": "Another project on the same host",
                "url": "https://docs.example.org/project/other/api/",
                "content": "This belongs to another project.",
            },
            {
                "title": "Lookalike host",
                "url": "https://docs-example.org/project/demo/api/",
                "content": "This is not the verified host.",
            },
        ]
    }

    outcomes = []

    outcomes.append(
        run_case(
            name="Matching PyPI and repository links allow scoped search",
            pypi_payload=matching_pypi,
            github_payload=matching_github,
            tavily_payload=verified_search_results,
            expected_status="verified",
            expected_docs_url=docs_url.rstrip("/"),
            expected_result_urls=[
                "https://docs.example.org/project/demo/api/",
            ],
        )
    )

    parent_path_pypi = {
        "info": {
            "name": "demo-package",
            "project_urls": {
                "Documentation": "https://docs.example.org",
                "Source": source_url,
            },
        }
    }
    nested_homepage_github = {
        "html_url": source_url,
        "homepage": "https://docs.example.org/project/demo/",
    }
    nested_path_results = {
        "results": [
            {
                "title": "Demo package API",
                "url": "https://docs.example.org/project/demo/api/",
                "content": "Official API reference.",
            },
            {
                "title": "Another project on the same host",
                "url": "https://docs.example.org/project/other/api/",
                "content": "This belongs to another project.",
            },
        ]
    }

    outcomes.append(
        run_case(
            name="Nested repository homepage narrows the verified search scope",
            pypi_payload=parent_path_pypi,
            github_payload=nested_homepage_github,
            tavily_payload=nested_path_results,
            expected_status="verified",
            expected_docs_url="https://docs.example.org/project/demo",
            expected_result_urls=[
                "https://docs.example.org/project/demo/api/",
            ],
        )
    )






    no_docs_pypi = {
        "info": {
            "name": "demo-package",
            "project_urls": {
                "Source": source_url,
            },
        }
    }
    no_docs_github = {
        "html_url": source_url,
        "homepage": "",
    }

    outcomes.append(
        run_case(
            name="Missing documentation link stops before web search",
            pypi_payload=no_docs_pypi,
            github_payload=no_docs_github,
            tavily_payload=None,
            expected_status="unverified",
        )
    )

    mismatched_github = {
        "html_url": source_url,
        "homepage": "https://unrelated.example.net/docs/",
    }

    outcomes.append(
        run_case(
            name="Conflicting documentation links are not trusted",
            pypi_payload=matching_pypi,
            github_payload=mismatched_github,
            tavily_payload=None,
            expected_status="unverified",
        )
    )

    unsafe_pypi = {
        "info": {
            "name": "demo-package",
            "project_urls": {
                "Documentation": "http://docs.example.org/project/demo/",
                "Source": source_url,
            },
        }
    }
    unsafe_github = {
        "html_url": source_url,
        "homepage": "http://docs.example.org/project/demo/",
    }

    outcomes.append(
        run_case(
            name="Non-HTTPS documentation link is rejected",
            pypi_payload=unsafe_pypi,
            github_payload=unsafe_github,
            tavily_payload=None,
            expected_status="unverified",
        )
    )

    passed_count = sum(outcomes)
    print(
        "\n=== Official documentation discovery evaluation ===\n"
        f"Passed: {passed_count}/{len(outcomes)}"
    )

    if passed_count != len(outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()