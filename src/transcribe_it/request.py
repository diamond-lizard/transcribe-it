#!/usr/bin/env python3
# Purpose: turn command-line values into one checked, immutable request.
# Usage: from transcribe_it.request import Request, build_request
"""What the user asked for. Reads file metadata but never writes anything."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from transcribe_it.errors import InvalidRequest

type Mode = Literal["verbatim", "clean"]
type DeviceChoice = Literal["auto", "cuda", "cpu"]

# The language value that lets Nano detect the language.
AUTO: str = "auto"

# Output formats, chosen by the output file's extension.
SUFFIXES: tuple[str, ...] = (".txt", ".srt", ".json")


@dataclass(frozen=True)
class Request:
    """One transcription job. Paths are absolute; language None means detect."""

    recording: Path
    output: Path
    model: Literal["nano"]
    language: str | None
    mode: Mode
    device: DeviceChoice
    force: bool
    skip_damaged: bool

    @property
    def suffix(self) -> str:
        """Return the output format as a lowercase extension."""
        return self.output.suffix.lower()


def _local_path(text: str, role: str) -> Path:
    """Return text as a path, refusing URLs and the "-" stream name."""
    if text == "-" or "://" in text:
        raise InvalidRequest(f"the {role} must be a local file, not a URL or stream")
    return Path(text)


def resolve_recording(text: str) -> Path:
    """Return the real path of a readable regular file."""
    try:
        path = _local_path(text, "recording").resolve(strict=True)
    except OSError as error:
        raise InvalidRequest(f"cannot open the recording: {error.strerror}") from error
    if not path.is_file() or not os.access(path, os.R_OK):
        raise InvalidRequest("the recording must be a readable regular file")
    return path


def resolve_output(text: str) -> Path:
    """Return the output path with a real parent, leaving its last part alone."""
    path = _local_path(text, "output")
    if path.suffix.lower() not in SUFFIXES:
        raise InvalidRequest(f"the output must end in one of: {', '.join(SUFFIXES)}")
    parent = path.parent.resolve()
    if not parent.is_dir():
        raise InvalidRequest("the output's directory doesn't exist")
    return parent / path.name


def build_request(
    recording: str,
    output: str,
    *,
    model: Literal["nano"],
    language: str,
    mode: Mode,
    device: DeviceChoice,
    force: bool,
    skip_damaged: bool,
) -> Request:
    """Return a request, or raise InvalidRequest if a path is unusable."""
    return Request(
        recording=resolve_recording(recording),
        output=resolve_output(output),
        model=model,
        language=None if language == AUTO else language,
        mode=mode,
        device=device,
        force=force,
        skip_damaged=skip_damaged,
    )
