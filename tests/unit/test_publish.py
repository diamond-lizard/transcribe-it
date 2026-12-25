#!/usr/bin/env python3
# Purpose: prove that output files are never lost, half-written or exposed.
# Usage: make test
"""Publish to real temporary directories."""

import os
import stat
from collections.abc import Iterator
from dataclasses import replace

import pytest

from transcribe_it.errors import TranscriptionError
from transcribe_it.publish import publish
from transcribe_it.request import Request
from transcribe_it.result import Segment

SEGMENTS = (Segment("Hello.", ()),)


class Interrupted(tuple[Segment, ...]):
    """Segments that act as if the user pressed Ctrl-C while they are read."""

    def __iter__(self) -> Iterator[Segment]:
        raise KeyboardInterrupt


def names(job: Request) -> set[str]:
    """Return the names of everything beside the output."""
    return {path.name for path in job.output.parent.iterdir()}


def test_new_output_is_complete_and_private(job: Request) -> None:
    publish(job, SEGMENTS)
    assert job.output.read_text() == "Hello.\n"
    assert stat.S_IMODE(job.output.stat().st_mode) == 0o600
    assert names(job) == {"talk.wav", "talk.txt"}


def test_output_that_appeared_meanwhile_is_kept(job: Request) -> None:
    job.output.write_text("old")
    with pytest.raises(TranscriptionError, match="--force"):
        publish(job, SEGMENTS)
    assert job.output.read_text() == "old"
    assert names(job) == {"talk.wav", "talk.txt"}


def test_force_replaces_the_output(job: Request) -> None:
    job.output.write_text("old")
    publish(replace(job, force=True), SEGMENTS)
    assert job.output.read_text() == "Hello.\n"
    assert names(job) == {"talk.wav", "talk.txt"}


def test_interruption_keeps_the_old_output(job: Request) -> None:
    job.output.write_text("old")
    with pytest.raises(KeyboardInterrupt):
        publish(replace(job, force=True), Interrupted(SEGMENTS))
    assert job.output.read_text() == "old"
    assert names(job) == {"talk.wav", "talk.txt"}


def test_recording_is_never_replaced(job: Request) -> None:
    os.link(job.recording, job.output)
    with pytest.raises(TranscriptionError, match="recording itself"):
        publish(replace(job, force=True), SEGMENTS)
    assert job.recording.read_bytes() == b"recording"
