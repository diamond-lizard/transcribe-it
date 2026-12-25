#!/usr/bin/env python3
# Purpose: prove that the real program refuses unsafe requests quickly.
# Usage: make test
"""Start Python without the launcher. No test here gets as far as the model."""

import os
import subprocess
import sys

from transcribe_it.privacy import PARENT_VARIABLE
from transcribe_it.request import Request


def python(*arguments: str, parent: str = "") -> subprocess.CompletedProcess[str]:
    """Run Python, claiming to come from the parent network namespace."""
    return subprocess.run(
        [sys.executable, *arguments],
        env={**os.environ, PARENT_VARIABLE: parent},
        capture_output=True,
        text=True,
        check=False,
    )


def start(job: Request, parent: str) -> subprocess.CompletedProcess[str]:
    """Run the package on job as the launcher would."""
    paths = [str(job.recording), "--output", str(job.output)]
    return python("-m", "transcribe_it", *paths, parent=parent)


def test_unblocked_network_is_refused(job: Request) -> None:
    result = start(job, os.readlink("/proc/self/ns/net"))
    assert (result.returncode, result.stdout) == (1, "")
    assert "run bin/transcribe-it" in result.stderr
    assert not job.output.exists()


def test_existing_output_is_refused_before_loading(job: Request) -> None:
    job.output.write_text("old")
    result = start(job, "net:[1]")
    assert result.returncode == 1 and "--force" in result.stderr
    assert "loading" not in result.stderr and job.output.read_text() == "old"


def test_command_line_does_not_import_slow_libraries() -> None:
    code = (
        "import sys, transcribe_it.__main__; print({'numpy', 'torch'} & {*sys.modules})"
    )
    assert python("-c", code).stdout == "set()\n"
