#!/usr/bin/env python3
# Purpose: decode any local recording to the raw audio that Nano needs.
# Usage: from transcribe_it.audio import open_audio
"""Streaming audio from ffmpeg, without temporary copies."""

import os
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from transcribe_it.chunks import SAMPLE_RATE
from transcribe_it.errors import TranscriptionError

# How long a decoder that is no longer needed may take to stop by itself.
STOP_TIMEOUT_S: float = 5.0


@dataclass(frozen=True)
class DecodedAudio:
    """A decoder's output, whose end counts only if the decoder succeeded."""

    process: subprocess.Popen[bytes]
    pipe: IO[bytes]

    def read(self, size: int, /) -> bytes:
        """Return up to size bytes, or none at the end.

        Raises TranscriptionError at the end if the decoder failed.
        """
        data = self.pipe.read(size)
        if not data and (status := self.process.wait()):
            raise TranscriptionError(
                f"ffmpeg could not decode the recording (status {status}); "
                "check that ffmpeg can read it and that it has an audio track"
            )
        return data


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Make sure that process has ended, by force if necessary."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def decoder(command: Sequence[str]) -> Iterator[DecodedAudio]:
    """Run command and yield its output, stopping it afterwards.

    Its messages are discarded, because they can describe a private recording.
    """
    # FFREPORT would make ffmpeg write a log file.
    environment = {key: val for key, val in os.environ.items() if key != "FFREPORT"}
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
        )
    except OSError as error:
        raise TranscriptionError("could not start ffmpeg; is it installed?") from error
    assert process.stdout is not None
    try:
        yield DecodedAudio(process, process.stdout)
    finally:
        process.stdout.close()
        _stop(process)


def open_audio(recording: Path) -> AbstractContextManager[DecodedAudio]:
    """Return the first audio track as 16 kHz mono 32-bit floats."""
    source = ["-protocol_whitelist", "file", "-i", str(recording), "-map", "0:a:0"]
    target = ["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", "-f", "f32le"]
    quiet = ["-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
    return decoder(["ffmpeg", *quiet, *source, *target, "pipe:1"])
