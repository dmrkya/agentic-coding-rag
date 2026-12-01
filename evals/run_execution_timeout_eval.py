from uuid import uuid4

from agentic_coding_rag.tools import code_execution


def main() -> None:
    """Verify that a long-running script is stopped by the timeout."""
    filename = f"timeout_eval_{uuid4().hex}.py"
    source = (
        "import time\n"
        f"time.sleep({code_execution.RUN_TIMEOUT_SECONDS + 1})\n"
        "print('This line should not be reached')\n"
    )

    try:
        code_execution.write_python_file(filename, source)
        result = code_execution.run_python_file(filename)

        print(f"Run result: {result}")

        assert result["timed_out"] is True, (
            "The script was not stopped by the configured timeout."
        )
        assert result["exit_code"] == -1, (
            "A timed-out script should return exit_code -1."
        )

        print("\nPASS: The long-running script was stopped by the timeout.")
    finally:
        target = code_execution.CODE_WORKSPACE / filename
        target.unlink(missing_ok=True)


if __name__ == "__main__":
    main()