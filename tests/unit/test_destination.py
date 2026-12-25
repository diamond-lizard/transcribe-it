#!/usr/bin/env python3
# Purpose: prove that unsafe destinations are refused before any work is done.
# Usage: make test
"""Check outputs in real temporary directories."""

import errno
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from transcribe_it.destination import check_output
from transcribe_it.errors import TranscriptionError
from transcribe_it.request import Request


def names(job: Request) -> set[str]:
    """Return the names of everything beside the output."""
    return {path.name for path in job.output.parent.iterdir()}


def test_check_leaves_nothing_behind(job: Request) -> None:
    check_output(job)
    assert names(job) == {"talk.wav"}


def test_existing_output_needs_force(job: Request) -> None:
    job.output.write_text("old")
    with pytest.raises(TranscriptionError, match="--force"):
        check_output(job)
    check_output(replace(job, force=True))
    assert job.output.read_text() == "old"


@pytest.mark.parametrize("make_alias", [os.link, os.symlink])
def test_recording_is_refused_even_with_force(
    job: Request, make_alias: Callable[[Path, Path], None]
) -> None:
    make_alias(job.recording, job.output)
    with pytest.raises(TranscriptionError):
        check_output(replace(job, force=True))


def test_directories_and_dangling_links_are_refused(job: Request) -> None:
    forced = replace(job, force=True)
    job.output.symlink_to("nowhere")
    with pytest.raises(TranscriptionError, match="not a regular file"):
        check_output(forced)
    job.output.unlink()
    job.output.mkdir()
    with pytest.raises(TranscriptionError, match="not a regular file"):
        check_output(forced)


@pytest.mark.parametrize(
    ("code", "suggests_force"), [(errno.EOPNOTSUPP, True), (errno.EACCES, False)]
)
def test_missing_link_support_is_found_early(
    job: Request, code: int, suggests_force: bool
) -> None:
    def refuse(source: Path, target: Path) -> None:
        raise OSError(code, os.strerror(code))

    with pytest.raises(TranscriptionError) as caught:
        check_output(job, link=refuse)
    assert ("--force" in str(caught.value)) == suggests_force
    assert names(job) == {"talk.wav"}
    check_output(replace(job, force=True), link=refuse)
