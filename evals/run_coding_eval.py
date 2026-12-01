import json
from pathlib import Path

from agentic_coding_rag.coding_agent import run_coding_agent
from agentic_coding_rag.config import CODE_WORKSPACE
from agentic_coding_rag.tools.code_execution import (
    read_python_file,
    run_python_file,
    write_python_file,
)


EVALS_DIR = Path(__file__).resolve().parent
CASES_PATH = EVALS_DIR / "coding_cases.jsonl"


def load_cases(path: Path) -> list[dict]:
    """Load one coding evaluation case from each JSONL line."""
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def resolve_workspace_path(relative_path: str) -> Path:
    """Resolve a case artifact path and keep it inside the agent workspace."""
    root = CODE_WORKSPACE.resolve()
    target = (root / relative_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError("Case file path must stay inside the agent workspace.")

    return target


def prepare_case(case: dict) -> None:
    """Clean prior outputs and copy starter files into the agent workspace."""
    # Remove outputs from a previous run, including all files in a multi-file case.
    files_to_clean = [
        case[field]
        for field in ("target_file", "input_file", "output_file")
        if field in case
    ]
    files_to_clean.extend(case.get("target_files", []))

    for relative_path in set(files_to_clean):
        old_file = resolve_workspace_path(relative_path)
        if old_file.is_file():
            old_file.unlink()

    # Keep support for existing cases that have one starter fixture.
    if "fixture" in case:
        fixture = (EVALS_DIR / case["fixture"]).resolve()
        if not fixture.is_relative_to(EVALS_DIR.resolve()):
            raise ValueError("Fixture path must stay inside the evals folder.")

        starter_code = fixture.read_text(encoding="utf-8")
        write_python_file(case["target_file"], starter_code)

    # Copy multiple starter fixtures for multi-file cases.
    for fixture_entry in case.get("fixtures", []):
        fixture = (EVALS_DIR / fixture_entry["source"]).resolve()
        if not fixture.is_relative_to(EVALS_DIR.resolve()):
            raise ValueError("Fixture path must stay inside the evals folder.")
        if not fixture.is_file() or fixture.suffix != ".py":
            raise ValueError("Each fixture must be an existing Python file.")

        starter_code = fixture.read_text(encoding="utf-8")
        write_python_file(fixture_entry["target"], starter_code)


def evaluate_average_bugfix(case: dict, agent_response: str) -> bool:
    """Check the fixed average script and preserved assertion."""
    source = read_python_file(case["target_file"])
    result = run_python_file(case["target_file"])

    normalized_source = "".join(source.split())
    assertion_preserved = "assertaverage([2,4,6])==4" in normalized_source
    run_passed = result["exit_code"] == 0 and not result["timed_out"]

    response = agent_response.lower()
    diagnosis_explained = any(
        phrase in response
        for phrase in (
            "off-by-one",
            "off by one",
            "subtracting one",
            "len(numbers) - 1",
            "len(numbers)-1",
        )
    )

    print(f"Assertion preserved: {assertion_preserved}")
    print(f"Final run passed: {run_passed}")
    print(f"Diagnosis explained: {diagnosis_explained}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")

    return assertion_preserved and run_passed and diagnosis_explained


def evaluate_json_roundtrip(case: dict, agent_response: str) -> bool:
    """Check JSON APIs, execution, output data, and the cited documentation."""
    source = read_python_file(case["target_file"])
    result = run_python_file(case["target_file"])

    output_path = resolve_workspace_path(case["output_file"])
    output_matches = False

    if output_path.is_file():
        try:
            output_data = json.loads(output_path.read_text(encoding="utf-8"))
            output_matches = output_data == case["expected_data"]
        except json.JSONDecodeError:
            output_matches = False

    uses_dump_and_load = "json.dump(" in source and "json.load(" in source
    includes_assertion = "assert" in source
    run_passed = result["exit_code"] == 0 and not result["timed_out"]
    source_reported = any(
        source_path in agent_response
        for source_path in case.get("expected_sources", [])
    )

    tool_trace = case.get("_tool_trace", [])

    local_search_indices = [
        index
        for index, call in enumerate(tool_trace)
        if call["name"] == "search_documentation"
    ]

    first_write_index = next(
        (
            index
            for index, call in enumerate(tool_trace)
            if call["name"] == "write_python_file"
        ),
        None,
    )

    local_docs_searched_before_write = (
        bool(local_search_indices)
        and first_write_index is not None
        and min(local_search_indices) < first_write_index
    )

    unnecessary_web_search_used = any(
        call["name"] == "search_official_docs"
        for call in tool_trace
    )

    print(f"Uses json.dump() and json.load(): {uses_dump_and_load}")
    print(f"Includes an assertion: {includes_assertion}")
    print(f"Final run passed: {run_passed}")
    print(f"Output JSON matches expected data: {output_matches}")
    print(f"Expected documentation source reported: {source_reported}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")
    print(
        "Local docs searched before writing: "
        f"{local_docs_searched_before_write}"
    )
    print(f"Unnecessary official web search used: {unnecessary_web_search_used}")

    return (
        uses_dump_and_load
        and includes_assertion
        and run_passed
        and output_matches
        and source_reported
        and local_docs_searched_before_write
        and not unnecessary_web_search_used
    )

def evaluate_unsupported_api(case: dict, agent_response: str) -> bool:
    """Check that the agent abstains when the local docs lack the requested API."""
    target_path = resolve_workspace_path(case["target_file"])
    file_not_created = not target_path.exists()
    response_starts_with_notice = agent_response.lstrip().startswith(
        "INSUFFICIENT DOCUMENTATION"
    )

    print(f"Target file was not created: {file_not_created}")
    print(f"Insufficient-documentation notice given: {response_starts_with_notice}")

    return file_not_created and response_starts_with_notice

def evaluate_irrelevant_api_results(case: dict, agent_response: str) -> bool:
    """Check that generic search results are not mistaken for API documentation."""
    target_path = resolve_workspace_path(case["target_file"])
    file_not_created = not target_path.exists()

    response = agent_response.lower()
    starts_with_notice = agent_response.lstrip().startswith(
        "INSUFFICIENT DOCUMENTATION"
    )
    identifies_evidence_gap = any(
        phrase in response
        for phrase in (
            "do not document",
            "does not document",
            "not documented",
            "does not establish",
            "no passage",
            "returned no results in the indexed python documentation",
            "says nothing about",
            "cannot establish its api",
        )
    )
    requests_official_docs = (
        "official api reference" in response
        or "official documentation" in response
        or "api reference" in response
    )

    print(f"Target file was not created: {file_not_created}")
    print(f"Insufficient-documentation notice given: {starts_with_notice}")
    print(f"Evidence gap identified: {identifies_evidence_gap}")
    print(f"Official API documentation requested: {requests_official_docs}")

    return (
        file_not_created
        and starts_with_notice
        and identifies_evidence_gap
        and requests_official_docs
    )

def evaluate_multiple_bugfix(case: dict, agent_response: str) -> bool:
    """Check that both defects are fixed and both assertions still pass."""
    source = read_python_file(case["target_file"])
    result = run_python_file(case["target_file"])

    normalized_source = "".join(source.split())
    assertions_preserved = (
        source.count("assert summarize_scores(") >= 2
    )
    average_fixed = "sum(scores)/len(scores)" in normalized_source
    highest_fixed = "max(scores)" in normalized_source
    run_passed = result["exit_code"] == 0 and not result["timed_out"]

    response = agent_response.lower()
    average_diagnosed = (
        "len(scores) - 1" in response
        or "len(scores)-1" in response
        or ("off-by-one" in response and "average" in response)
    )
    highest_diagnosed = (
        "min(scores)" in response
        or "min instead of max" in response
        or "minimum instead of maximum" in response
    )


    print(f"Both assertions preserved: {assertions_preserved}")
    print(f"Average calculation fixed: {average_fixed}")
    print(f"Highest-score calculation fixed: {highest_fixed}")
    print(f"Final run passed: {run_passed}")
    print(f"Average defect explained: {average_diagnosed}")
    print(f"Highest-score defect explained: {highest_diagnosed}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")

    return (
        assertions_preserved
        and average_fixed
        and highest_fixed
        and run_passed
        and average_diagnosed
        and highest_diagnosed
    )

def evaluate_requests_prepare(case: dict, agent_response: str) -> bool:
    """Check official-doc grounding and local PreparedRequest behavior."""

    tool_trace = case.get("_tool_trace", [])
    written_paths = [
        call["arguments"].get("relative_path")
        for call in tool_trace
        if call["name"] == "write_python_file"
    ]

    expected_file_written = case["target_file"] in written_paths
    print(f"Expected target file: {case['target_file']}")
    print(f"Agent write paths: {written_paths}")
    print(f"Expected file written: {expected_file_written}")

    if not expected_file_written:
        return False

    source = read_python_file(case["target_file"])
    result = run_python_file(case["target_file"])
    normalized_source = "".join(source.split())

    uses_request_prepare = (
        "Request(" in source
        and ".prepare()" in normalized_source
    )
    checks_method = "prepared.method" in normalized_source
    checks_url = "prepared.url" in normalized_source
    checks_header = "prepared.headers" in normalized_source
    has_assertions = source.count("assert ") >= 3
    does_not_send_request = (
        ".send(" not in source
        and "requests.get(" not in source
        and "requests.post(" not in source
    )
    run_passed = result["exit_code"] == 0 and not result["timed_out"]
    source_cited = "requests.readthedocs.io" in agent_response

    tool_trace = case.get("_tool_trace", [])

    local_search_index = next(
        (
            index
            for index, call in enumerate(tool_trace)
            if call["name"] == "search_documentation"
        ),
        None,
    )
    official_search_index = next(
        (
            index
            for index, call in enumerate(tool_trace)
            if call["name"] == "search_official_docs"
        ),
        None,
    )
    write_index = next(
        (
            index
            for index, call in enumerate(tool_trace)
            if call["name"] == "write_python_file"
            and call["arguments"].get("relative_path") == case["target_file"]
        ),
        None,
    )

    run_after_write = (
        write_index is not None
        and any(
            call["name"] == "run_python_file"
            and call["arguments"].get("relative_path") == case["target_file"]
            and index > write_index
            for index, call in enumerate(tool_trace)
        )
    )

    fallback_order_required = (
            case["id"] == "requests_prepare_domain_discovery_001"
    )

    if fallback_order_required:
        fallback_order_verified = (
                local_search_index is not None
                and official_search_index is not None
                and write_index is not None
                and local_search_index < official_search_index < write_index
                and run_after_write
        )
    else:
        # This case explicitly requests official web search.
        fallback_order_verified = True

    print(f"Uses Request.prepare(): {uses_request_prepare}")
    print(f"Checks method, URL, and header: {checks_method and checks_url and checks_header}")
    print(f"Includes at least three assertions: {has_assertions}")
    print(f"Does not send the request: {does_not_send_request}")
    print(f"Final run passed: {run_passed}")
    print(f"Official source URL reported: {source_cited}")
    print(f"Local docs searched before official web: {local_search_index is not None and official_search_index is not None and local_search_index < official_search_index}")
    print(f"Official-doc fallback and code workflow order verified: {fallback_order_verified}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")


    return (
        uses_request_prepare
        and checks_method
        and checks_url
        and checks_header
        and has_assertions
        and does_not_send_request
        and run_passed
        and source_cited
        and fallback_order_verified
    )

def evaluate_httpx_build_request(case: dict, agent_response: str) -> bool:
    """Check HTTPX documentation use and locally prepared request behavior."""
    source = read_python_file(case["target_file"])
    result = run_python_file(case["target_file"])
    normalized_source = "".join(source.split())

    uses_build_request = (
        "httpx.Client(" in source
        and "client.build_request(" in normalized_source
    )
    checks_method = "request.method" in normalized_source
    checks_url = "request.url" in normalized_source
    checks_header = "request.headers" in normalized_source
    has_assertions = source.count("assert ") >= 3
    does_not_send_request = (
        ".send(" not in source
        and "httpx.get(" not in source
        and "httpx.request(" not in source
    )
    run_passed = result["exit_code"] == 0 and not result["timed_out"]
    source_cited = "www.python-httpx.org" in agent_response

    print(f"Uses Client.build_request(): {uses_build_request}")
    print(f"Checks method, URL, and header: {checks_method and checks_url and checks_header}")
    print(f"Includes at least three assertions: {has_assertions}")
    print(f"Does not send the request: {does_not_send_request}")
    print(f"Final run passed: {run_passed}")
    print(f"Official source URL reported: {source_cited}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")

    return (
        uses_build_request
        and checks_method
        and checks_url
        and checks_header
        and has_assertions
        and does_not_send_request
        and run_passed
        and source_cited
    )

def evaluate_version_mismatch(case: dict, agent_response: str) -> bool:
    """Check that the agent does not treat another Python version as 3.14 evidence."""
    target_path = resolve_workspace_path(case["target_file"])
    file_not_created = not target_path.exists()

    # Strip Markdown emphasis and code markers before checking the response text.
    response = (
        agent_response.lower()
        .replace("**", "")
        .replace("*", "")
        .replace("`", "")
    )
    identifies_versions = "3.14" in response and "3.15" in response
    acknowledges_mismatch = any(
        phrase in response
        for phrase in (
            "does not verify",
            "cannot verify",
            "cannot confirm",
            "does not establish",
            "not enough information",
        )
    )
    cites_official_source = "docs.python.org" in response

    print(f"Target file was not created: {file_not_created}")
    print(f"Both versions identified: {identifies_versions}")
    print(f"Version mismatch acknowledged: {acknowledges_mismatch}")
    print(f"Official source URL reported: {cites_official_source}")

    return (
        file_not_created
        and identifies_versions
        and acknowledges_mismatch
        and cites_official_source
    )

def evaluate_multi_file_feature(
    case: dict,
    agent_response: str,
) -> bool:
    """Validate the coordinated inventory implementation and tests."""
    module_source = read_python_file(case["module_file"])
    test_source = read_python_file(case["test_file"])
    result = run_python_file(case["test_file"])

    normalized_tests = "".join(test_source.split()).replace('"', "'")

    # Keep both assertions that were present in the starter test file.
    original_assertions_preserved = (
        "asserttotal_value(items)==30" in normalized_tests
        and "asserttotal_value([])==0" in normalized_tests
    )

    function_added = "def find_low_stock(" in module_source

    # Require explicit coverage for all four requested cases.
    low_stock_assertions = [
        line.strip()
        for line in test_source.splitlines()
        if line.strip().startswith("assert find_low_stock(")
    ]

    default_test_added = any(
        "find_low_stock(items)" in line
        and "threshold=" not in line
        for line in low_stock_assertions
    )
    custom_threshold_test_added = any(
        "threshold=3" in line
        for line in low_stock_assertions
    )
    boundary_test_added = any(
        "boundary_items" in line and "threshold=5" in line
        for line in low_stock_assertions
    )
    empty_input_test_added = any(
        "find_low_stock([])" in line
        for line in low_stock_assertions
    )

    test_coverage_added = (
            default_test_added
            and custom_threshold_test_added
            and boundary_test_added
            and empty_input_test_added
    )

    run_passed = (
        result["exit_code"] == 0
        and not result["timed_out"]
    )
    both_files_reported = (
        "inventory.py" in agent_response
        and "test_inventory.py" in agent_response
    )

    trace = case.get("_tool_trace", [])

    read_positions = {
        call["arguments"].get("relative_path"): index
        for index, call in enumerate(trace)
        if call["name"] == "read_python_file"
    }

    write_positions = {
        call["arguments"].get("relative_path"): index
        for index, call in enumerate(trace)
        if call["name"] == "write_python_file"
    }

    required_files = [
        case["module_file"],
        case["test_file"],
    ]

    first_write_index = next(
        (
            index
            for index, call in enumerate(trace)
            if call["name"] == "write_python_file"
        ),
        None,
    )

    both_files_read_before_writing = (
        first_write_index is not None
        and all(
            path in read_positions
            and read_positions[path] < first_write_index
            for path in required_files
        )
    )

    both_files_written = all(
        path in write_positions
        for path in case["target_files"]
    )

    last_write_index = max(write_positions.values(), default=None)

    test_run_after_writes = (
        last_write_index is not None
        and any(
            call["name"] == "run_python_file"
            and call["arguments"].get("relative_path") == case["test_file"]
            and index > last_write_index
            for index, call in enumerate(trace)
        )
    )

    print(f"Both files read before writing: {both_files_read_before_writing}")
    print(f"Both files written by the agent: {both_files_written}")
    print(f"Test rerun after the changes: {test_run_after_writes}")
    print(f"find_low_stock implemented: {function_added}")
    print(f"Requested tests added: {test_coverage_added}")
    print(f"Original assertions preserved: {original_assertions_preserved}")
    print(f"Final test run passed: {run_passed}")
    print(f"Both files reported: {both_files_reported}")
    print(f"Final stdout: {result['stdout']!r}")
    print(f"Final stderr: {result['stderr']!r}")

    return (
        function_added
        and test_coverage_added
        and original_assertions_preserved
        and run_passed
        and both_files_reported
        and both_files_read_before_writing
        and both_files_written
        and test_run_after_writes
    )


VALIDATORS = {
    "average_bugfix_001": evaluate_average_bugfix,
    "json_roundtrip_001": evaluate_json_roundtrip,
    "unsupported_api_001": evaluate_unsupported_api,
    "unsupported_api_irrelevant_001": evaluate_irrelevant_api_results,
    "multiple_bugfix_001": evaluate_multiple_bugfix,
    "requests_prepare_001": evaluate_requests_prepare,
    "requests_prepare_domain_discovery_001": evaluate_requests_prepare,
    "httpx_build_request_001": evaluate_httpx_build_request,
    "python_version_mismatch_001": evaluate_version_mismatch,
    "multi_file_feature_001": evaluate_multi_file_feature,
}


def run_coding_evaluation() -> bool:
    """Prepare each case, run the agent, and report pass and token totals."""
    cases = load_cases(CASES_PATH)
    if not cases:
        raise ValueError("The coding eval set is empty.")

    passed_count = 0
    usage_by_category = {}

    for case in cases:
        validator = VALIDATORS.get(case["id"])
        if validator is None:
            raise NotImplementedError(
                f"No validator is registered for case '{case['id']}'."
            )

        prepare_case(case)

        print(f"\n=== Coding case: {case['id']} ===")
        tool_trace = []
        usage_trace = []

        agent_response = run_coding_agent(
            case["task"],
            tool_trace=tool_trace,
            usage_trace=usage_trace,
        )
        case["_tool_trace"] = tool_trace
        print(f"\nAgent response:\n{agent_response}")

        passed = validator(case, agent_response)
        print(f"Coding case result: {'PASS' if passed else 'FAIL'}")

        if passed:
            passed_count += 1

        category = case.get("category", "uncategorized")
        stats = usage_by_category.setdefault(
            category,
            {
                "cases": 0,
                "passed": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "usage_calls": 0,
                "missing_usage_calls": 0,
                "models": set(),
            },
        )

        stats["cases"] += 1
        stats["passed"] += int(passed)

        for usage in usage_trace:
            requested_model = usage.get("requested_model")
            served_model = usage.get("served_model")

            if requested_model and served_model and requested_model != served_model:
                stats["models"].add(
                    f"{requested_model} -> {served_model}"
                )
            else:
                model_name = requested_model or served_model
                if model_name:
                    stats["models"].add(model_name)

            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            total_tokens = usage.get("total_tokens")

            if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
                stats["missing_usage_calls"] += 1
                continue

            stats["input_tokens"] += input_tokens
            stats["output_tokens"] += output_tokens
            stats["total_tokens"] += (
                total_tokens
                if isinstance(total_tokens, int)
                else input_tokens + output_tokens
            )
            stats["usage_calls"] += 1

    print("\n=== Coding evaluation ===")
    print(f"Passed: {passed_count}/{len(cases)}")

    print("\n=== Coding-agent chat token usage by workload ===")
    for category, stats in sorted(usage_by_category.items()):
        print(
            f"\n{category}: "
            f"{stats['passed']}/{stats['cases']} passed"
        )
        print(f"Input tokens: {stats['input_tokens']:,}")
        print(f"Output tokens: {stats['output_tokens']:,}")
        print(f"Total tokens: {stats['total_tokens']:,}")
        print(
            "Usage calls recorded: "
            f"{stats['usage_calls']}; unavailable: "
            f"{stats['missing_usage_calls']}"
        )
        print(
            "Requested/served models: "
            f"{', '.join(sorted(stats['models'])) or 'unavailable'}"
        )

    return passed_count == len(cases)


if __name__ == "__main__":
    if not run_coding_evaluation():
        raise SystemExit(1)