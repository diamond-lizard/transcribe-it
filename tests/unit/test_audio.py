#!/usr/bin/env python3
# Purpose: prove that decoder failures are reported and decoders are stopped.
# Usage: make test
"""Run tiny programs in place of ffmpeg."""

import subprocess
import sys

import pytest

from transcribe_it.audio import decoder
from transcribe_it.chunks import windows
from transcribe_it.errors import TranscriptionError

# Writes one second of silence.
SILENCE = "import sys; sys.stdout.buffer.write(bytes(64_000)); sys.stdout.flush(); "


def python(code: str) -> list[str]:
    """Return a command that runs code in place of ffmpeg."""
    return [sys.executable, "-c", code]


def consume_partly(running: list[subprocess.Popen[bytes]]) -> None:
    """Fail while the decoder still has output, after recording its process."""
    with decoder(python(SILENCE + "import time; time.sleep(60)")) as audio:
        running.append(audio.process)
        audio.read(4)
        raise KeyError("consumer failed")


def test_successful_output_is_streamed() -> None:
    with decoder(python(SILENCE)) as audio:
        (window,) = windows(audio)
    assert window.samples.size == 16_000


@pytest.mark.parametrize("code", ["", SILENCE])
def test_failure_is_reported_whatever_was_decoded(code: str) -> None:
    command = python(code + "raise SystemExit(7)")
    with pytest.raises(TranscriptionError, match="status 7"), decoder(command) as audio:
        list(windows(audio))


@pytest.mark.parametrize("skip_damaged", [False, True])
def test_failure_suggests_skipping_damage_only_if_not_already(
    skip_damaged: bool,
) -> None:
    command = python("raise SystemExit(7)")
    with (
        pytest.raises(TranscriptionError) as failure,
        decoder(command, skip_damaged=skip_damaged) as audio,
    ):
        list(windows(audio))
    assert ("--skip-damaged" in str(failure.value)) is not skip_damaged


def test_consumer_error_stops_the_decoder_and_is_not_masked() -> None:
    running: list[subprocess.Popen[bytes]] = []
    with pytest.raises(KeyError, match="consumer failed"):
        consume_partly(running)
    assert running[0].returncode is not None


def test_missing_decoder_names_ffmpeg() -> None:
    with pytest.raises(TranscriptionError, match="ffmpeg"), decoder(["/nonexistent"]):
        pass


def test_ffmpeg_log_setting_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FFREPORT", "file=leak.log")
    code = "import os; print('FFREPORT' in os.environ, end='')"
    with decoder(python(code)) as audio:
        assert audio.read(100) == b"False"
