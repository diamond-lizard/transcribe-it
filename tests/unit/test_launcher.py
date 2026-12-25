#!/usr/bin/env python3
# Purpose: prove that bin/transcribe-it starts Python correctly or not at all.
# Usage: make test
"""Run the real launcher in a throwaway project with stand-in programs."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).parents[2] / "bin" / "transcribe-it"

# Runs the command after "--", as unshare does, and records its own options.
UNSHARE = 'echo "$1 $2"; shift 2; exec "$@"'

# Shows everything that the launcher is responsible for passing on.
PYTHON = 'printf "%s\\n" "$PWD" "$ACTIVATED" "$TRANSCRIBE_IT_PARENT_NETNS" "$@"'


def write_program(path: Path, body: str) -> None:
    """Create an executable shell script."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Return a project with the real launcher and stand-in programs."""
    root = tmp_path / "my project"
    (root / "bin").mkdir(parents=True)
    shutil.copy(LAUNCHER, root / "bin")
    write_program(root / ".venv" / "bin" / "python", PYTHON)
    write_program(root / "tools" / "unshare", UNSHARE)
    (root / ".venv" / "bin" / "activate").write_text("export ACTIVATED=yes\n")
    return root


def launch(
    project: Path, command: Path, cwd: Path, *arguments: str
) -> subprocess.CompletedProcess[str]:
    """Run command in cwd with the stand-in unshare first on PATH."""
    return subprocess.run(
        [command, *arguments],
        cwd=cwd,
        env={**os.environ, "PATH": f"{project / 'tools'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_symlinked_launch_keeps_directory_and_arguments(
    project: Path, tmp_path: Path
) -> None:
    (tmp_path / "first").symlink_to(project / "bin" / "transcribe-it")
    (tmp_path / "second").symlink_to("first")
    elsewhere = tmp_path / "else where"
    elsewhere.mkdir()
    arguments = ["my talk.wav", "--output", "my talk.txt"]
    result = launch(project, tmp_path / "second", elsewhere, *arguments)
    assert result.stdout.splitlines() == [
        "-rn --",
        str(elsewhere),
        "yes",
        os.readlink("/proc/self/ns/net"),
        "-I",
        "-m",
        "transcribe_it",
        *arguments,
    ]


def test_python_never_starts_without_isolation(project: Path) -> None:
    write_program(project / "tools" / "unshare", "echo not permitted >&2; exit 1")
    result = launch(project, project / "bin" / "transcribe-it", project, "--help")
    assert (result.returncode, result.stdout) == (1, "")


def test_missing_environment_names_the_remedy(project: Path) -> None:
    shutil.rmtree(project / ".venv")
    result = launch(project, project / "bin" / "transcribe-it", project, "--help")
    assert (result.returncode, result.stdout) == (1, "")
    assert "make setup" in result.stderr
