from agentic_coding_rag.tools.web_search import search_official_docs


def check_unapproved_domain_is_rejected() -> None:
    """Confirm that unapproved documentation domains are rejected."""
    try:
        search_official_docs(
            "Python pathlib documentation",
            ["example.com"],
        )
    except ValueError as error:
        message = str(error)
        assert "Unapproved documentation domain" in message
        print("PASS: Unapproved domain was rejected.")
        print(f"Error: {message}")
    else:
        raise AssertionError(
            "Expected an unapproved domain to raise ValueError."
        )


if __name__ == "__main__":
    check_unapproved_domain_is_rejected()