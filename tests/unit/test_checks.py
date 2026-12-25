#!/usr/bin/env python3
# Purpose: prove that tools/checks.sh reports and logs failures truthfully.
# Usage: make test
"""Run the check runner in a throwaway project with stand-in tools."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).parents[2] / "tools" / "checks.sh"
TOOLS = ("ruff", "mypy", "python", "uv")


def write_tool(project: Path, name: str, status: int = 0) -> None:
    """Create a stand-in tool that records its call and exits with status."""
    tool = project / ".venv" / "bin" / name
    tool.write_text(
        "#!/bin/sh\n"
        f'echo "{name} $1" >> calls\n'
        f"echo {name}-stdout\n"
        f"echo {name}-stderr >&2\n"
        f"exit {status}\n"
    )
    tool.chmod(0o755)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Return a project holding the real runner and tools that all succeed."""
    (tmp_path / "tools").mkdir()
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(RUNNER, tmp_path / "tools")
    for name in TOOLS:
        write_tool(tmp_path, name)
    return tmp_path


def run(project: Path, target: str) -> subprocess.CompletedProcess[str]:
    """Run one target with the stand-in uv first on PATH."""
    path = f"{project / '.venv' / 'bin'}:{os.environ['PATH']}"
    return subprocess.run(
        [project / "tools" / "checks.sh", target],
        env={**os.environ, "PATH": path},
        capture_output=True,
        text=True,
        check=False,
    )


def calls(project: Path) -> list[str]:
    """Return the stand-in tool calls in order."""
    record = project / "calls"
    return record.read_text().splitlines() if record.exists() else []


def read_log(project: Path) -> str:
    """Return the contents of the only log."""
    (log,) = (project / "scratch" / "test-logs").iterdir()
    return log.read_text()


def test_passing_target_runs_every_stage_in_order(project: Path) -> None:
    assert run(project, "test").returncode == 0
    assert calls(project) == ["ruff check", "ruff format", "mypy src", "python -m"]
    assert "result: test exit 0" in read_log(project)


def test_first_failure_stops_the_run_and_keeps_both_streams(project: Path) -> None:
    write_tool(project, "mypy", status=3)
    assert run(project, "test").returncode == 3
    assert calls(project) == ["ruff check", "ruff format", "mypy src"]
    log = read_log(project)
    assert "mypy-stdout" in log and "mypy-stderr" in log
    assert "result: test exit 3" in log


def test_unusable_log_directory_fails_before_any_stage(project: Path) -> None:
    (project / "scratch").write_text("not a directory")
    assert run(project, "test").returncode == 1
    assert calls(project) == []


def test_setup_leaves_an_unsuitable_environment_alone(project: Path) -> None:
    write_tool(project, "python", status=1)
    assert run(project, "setup").returncode == 1
    assert calls(project) == ["python -c"]


def test_setup_locks_only_when_there_is_no_lock(project: Path) -> None:
    assert run(project, "setup").returncode == 0
    (project / "uv.lock").touch()
    assert run(project, "setup").returncode == 0
    assert calls(project) == ["python -c", "uv lock", "uv sync", "python -c", "uv sync"]
