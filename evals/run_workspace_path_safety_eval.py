from uuid import uuid4

from agentic_coding_rag.tools import code_execution


def expect_path_rejected(label: str, action, cleanup_path) -> None:
    """Check that a file tool rejects a path outside the workspace."""
    try:
        action()
    except ValueError as error:
        assert "must stay inside the agent workspace" in str(error)
        print(f"PASS: {label} rejected the outside path.")
    else:
        raise AssertionError(f"{label} accepted an outside path.")
    finally:
        # Remove the file if a regression accidentally allowed a write.
        cleanup_path.unlink(missing_ok=True)


def main() -> None:
    workspace = code_execution.CODE_WORKSPACE.resolve()
    filename = f"workspace_escape_{uuid4().hex}.py"
    outside_target = workspace.parent / filename

    # Check both a parent-directory traversal and an absolute outside path.
    outside_paths = [
        f"../{filename}",
        str(outside_target),
    ]

    for outside_path in outside_paths:
        expect_path_rejected(
            "write_python_file",
            lambda path=outside_path: code_execution.write_python_file(
                path,
                "print('This file must not be written')\n",
            ),
            outside_target,
        )
        expect_path_rejected(
            "read_python_file",
            lambda path=outside_path: code_execution.read_python_file(path),
            outside_target,
        )
        expect_path_rejected(
            "run_python_file",
            lambda path=outside_path: code_execution.run_python_file(path),
            outside_target,
        )

    assert not outside_target.exists(), "An outside file was created."
    print("\nPASS: No file was created outside the agent workspace.")


if __name__ == "__main__":
    main()