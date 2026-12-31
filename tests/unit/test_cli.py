#!/usr/bin/env python3
# Purpose: prove the command's exit statuses and what it prints where.
# Usage: make test
"""Run the command line, replacing only the transcription itself."""

from dataclasses import replace

import pytest

from transcribe_it.__main__ import run
from transcribe_it.errors import TranscriptionError
from transcribe_it.request import Request


def interrupted(request: Request) -> None:
    """Act as if the user pressed Ctrl-C during transcription."""
    raise KeyboardInterrupt


def failing(request: Request) -> None:
    """Fail as an ordinary problem would."""
    raise TranscriptionError("no usable GPU was found")


def arguments(job: Request, *extra: str) -> list[str]:
    """Return valid arguments for job, followed by extra ones."""
    return [str(job.recording), "--output", str(job.output), *extra]


def test_options_reach_the_request(job: Request) -> None:
    seen: list[Request] = []
    assert run(arguments(job, "--language", "en"), seen.append) == 0
    assert seen == [job]


def test_skip_damaged_is_requested_explicitly(job: Request) -> None:
    seen: list[Request] = []
    assert run(arguments(job, "--language", "en", "--skip-damaged"), seen.append) == 0
    assert seen == [replace(job, skip_damaged=True)]


def test_help_goes_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--help"]) == 0
    captured = capsys.readouterr()
    assert "--output FILE" in captured.out and captured.err == ""


@pytest.mark.parametrize(
    "extra",
    [
        ["--output", "second.txt"],
        ["--language", "xx"],
        ["--model", "2b"],
        ["--device", "tpu"],
        ["--unknown"],
        ["second.wav"],
    ],
)
def test_usage_errors(
    job: Request, extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(arguments(job, *extra), failing) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "Usage: transcribe-it" in captured.err


@pytest.mark.parametrize("output", [[], ["--output", "talk.md"]])
def test_output_must_be_a_supported_file(job: Request, output: list[str]) -> None:
    assert run([str(job.recording), *output], failing) == 2


def test_failure_is_one_line(job: Request, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(arguments(job), failing) == 1
    assert capsys.readouterr() == ("", "Error: no usable GPU was found\n")


def test_interrupt_is_silent(job: Request, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(arguments(job), interrupted) == 1
    assert capsys.readouterr() == ("", "")
