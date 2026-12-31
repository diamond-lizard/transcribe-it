#!/usr/bin/env python3
# Purpose: prove which paths and options make a valid request.
# Usage: make test
"""Build requests from real temporary files."""

from pathlib import Path

import pytest

from transcribe_it.errors import InvalidRequest
from transcribe_it.request import Request, build_request


def build(recording: Path | str, output: Path | str, language: str = "en") -> Request:
    """Build a request with ordinary options."""
    return build_request(
        str(recording),
        str(output),
        model="nano",
        language=language,
        mode="verbatim",
        device="auto",
        force=False,
        skip_damaged=False,
    )


def test_relative_paths_use_the_callers_directory(
    job: Request, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(job.recording.parent)
    request = build("talk.wav", "talk.txt")
    assert (request.recording, request.output) == (job.recording, job.output)


def test_auto_language_means_detect(job: Request) -> None:
    assert build(job.recording, job.output, "auto").language is None


def test_format_ignores_case(job: Request) -> None:
    assert build(job.recording, job.output.with_suffix(".SRT")).suffix == ".srt"


def test_output_symlink_is_not_followed(job: Request) -> None:
    job.output.symlink_to(job.recording)
    assert build(job.recording, job.output).output == job.output


@pytest.mark.parametrize("name", ["-", "https://example.com/talk.wav", "missing.wav"])
def test_unusable_recording_is_rejected(job: Request, name: str) -> None:
    with pytest.raises(InvalidRequest):
        build(name, job.output)


def test_directory_is_not_a_recording(job: Request) -> None:
    with pytest.raises(InvalidRequest, match="regular file"):
        build(job.recording.parent, job.output)


@pytest.mark.parametrize("name", ["-", "talk", "talk.md", ".txt", "missing/talk.txt"])
def test_unusable_output_is_rejected(
    job: Request, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(job.recording.parent)
    with pytest.raises(InvalidRequest):
        build(job.recording, name)
