#!/usr/bin/env python3
# Purpose: data shared by the unit tests.
# Usage: make test
"""Fixtures built from real temporary files."""

from pathlib import Path

import pytest

from transcribe_it.request import Request


@pytest.fixture
def job(tmp_path: Path) -> Request:
    """Return a request for an existing recording and a new text file."""
    recording = tmp_path / "talk.wav"
    recording.write_bytes(b"recording")
    return Request(
        recording=recording,
        output=tmp_path / "talk.txt",
        model="nano",
        language="en",
        mode="verbatim",
        device="auto",
        force=False,
        skip_damaged=False,
    )
