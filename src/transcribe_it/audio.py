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
    skip_damaged: bool

    def read(self, size: int, /) -> bytes:
        """Return up to size bytes, or none at the end.

        Raises TranscriptionError at the end if the decoder failed.
        """
        data = self.pipe.read(size)
        if not data and (status := self.process.wait()):
            raise TranscriptionError(_failure(status, self.skip_damaged))
        return data


def _failure(status: int, skip_damaged: bool) -> str:
    """Return the message for a decoder that ended with status.

    It suggests --skip-damaged only if that isn't already in use.
    """
    if skip_damaged:
        return (
            f"ffmpeg could not decode the recording (status {status}); "
            "check that ffmpeg can read it and that it has an audio track"
        )
    return (
        f"ffmpeg could not decode the whole recording (status {status}); "
        "check that it has an audio track, or use --skip-damaged to leave out "
        "damaged parts"
    )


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
def decoder(
    command: Sequence[str], *, skip_damaged: bool = False
) -> Iterator[DecodedAudio]:
    """Run command and yield its output, stopping it afterwards.

    Its messages are discarded, because they can describe a private recording.
    skip_damaged says whether command tolerates damage, which changes only what
    a failure suggests.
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
        yield DecodedAudio(process, process.stdout, skip_damaged)
    finally:
        process.stdout.close()
        _stop(process)


def open_audio(
    recording: Path, *, skip_damaged: bool
) -> AbstractContextManager[DecodedAudio]:
    """Return the first audio track as 16 kHz mono 32-bit floats.

    Unless skip_damaged is true, any part that can't be read or decoded is a
    failure.
    """
    source = ["-protocol_whitelist", "file", "-i", str(recording), "-map", "0:a:0"]
    target = ["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", "-f", "f32le"]
    quiet = ["-nostdin", "-hide_banner", "-loglevel", "error"]
    # Without -xerror, ffmpeg drops what it can't read or decode and can still
    # exit 0, which would publish an incomplete transcript as a complete one.
    strict = [] if skip_damaged else ["-xerror"]
    command = ["ffmpeg", *quiet, *strict, *source, *target, "pipe:1"]
    return decoder(command, skip_damaged=skip_damaged)
