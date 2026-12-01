"""Run the project's retrieval, coding, and safety evaluations."""

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIRECTORY = Path(__file__).resolve().parent

EVAL_SCRIPTS = [
    "run_retrieval_eval.py",
    "run_coding_eval.py",
    "run_web_search_safety_eval.py",
    "run_web_failure_eval.py",
    "run_web_injection_eval.py",
    "run_workspace_path_safety_eval.py",
    "run_execution_timeout_eval.py",
    "run_official_doc_discovery_eval.py",
]


def main() -> int:
    """Run every eval script and return a failing exit code if any fail."""
    environment = os.environ.copy()

    # Make the src package importable when the runner starts child processes.
    source_directory = str(PROJECT_ROOT / "src")
    current_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        path
        for path in (source_directory, current_pythonpath)
        if path
    )

    results = []

    for script_name in EVAL_SCRIPTS:
        script_path = EVAL_DIRECTORY / script_name
        print(f"\n{'=' * 72}")
        print(f"Running: {script_name}")
        print("=" * 72)

        if not script_path.is_file():
            print(f"FAIL: Eval script not found: {script_path}")
            results.append((script_name, False))
            continue

        completed = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            env=environment,
            check=False,
        )
        passed = completed.returncode == 0
        results.append((script_name, passed))

        print(
            f"\n{'PASS' if passed else 'FAIL'}: "
            f"{script_name} (exit code {completed.returncode})"
        )

    print(f"\n{'=' * 72}")
    print("=== Combined evaluation summary ===")

    for script_name, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {script_name}")

    passed_count = sum(passed for _, passed in results)
    print(f"\nPassed eval scripts: {passed_count}/{len(results)}")

    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())