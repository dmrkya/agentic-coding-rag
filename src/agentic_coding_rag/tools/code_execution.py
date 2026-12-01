import subprocess
import sys
from pathlib import Path

from agentic_coding_rag.config import CODE_WORKSPACE


RUN_TIMEOUT_SECONDS = 10


def _resolve_workspace_file(relative_path: str) -> Path:
    """Resolve a Python file and ensure its path stays inside the agent workspace."""
    workspace = CODE_WORKSPACE.resolve()
    target = (workspace / relative_path).resolve()

    if not target.is_relative_to(workspace):
        raise ValueError("File path must stay inside the agent workspace.")

    if target.suffix != ".py":
        raise ValueError("Only Python (.py) files are allowed.")

    return target


def write_python_file(relative_path: str, source_code: str) -> str:
    """Write generated Python code inside the agent workspace."""
    target = _resolve_workspace_file(relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source_code, encoding="utf-8")

    return f"Wrote Python file: {relative_path}"

def read_python_file(relative_path: str) -> str:
    """Read a Python file from the agent workspace."""
    target = _resolve_workspace_file(relative_path)

    if not target.is_file():
        raise FileNotFoundError(f"Python file not found: {relative_path}")

    return target.read_text(encoding="utf-8")


def run_python_file(relative_path: str) -> dict[str, str | int | bool]:
    """Run a workspace Python file and return its output or timeout status."""
    target = _resolve_workspace_file(relative_path)

    if not target.is_file():
        raise FileNotFoundError(f"Python file not found: {relative_path}")

    try:
        result = subprocess.run(
            [sys.executable, str(target)],
            cwd=CODE_WORKSPACE,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return {
            "exit_code": -1,
            "stdout": error.stdout or "",
            "stderr": error.stderr or "",
            "timed_out": True,
        }

    return {
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "timed_out": False,
    }

if __name__ == "__main__":
    write_message = write_python_file(
        "smoke_test.py",
        'print("Python runner works")\n',
    )
    print(write_message)

    result = run_python_file("smoke_test.py")
    print(result)