#!/usr/bin/env python3
# Purpose: the order of work for one transcription.
# Usage: from transcribe_it.workflow import transcribe
"""Transcription as a sequence of steps that are passed in."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from transcribe_it.chunks import ByteSource, Window, windows
from transcribe_it.request import Request
from transcribe_it.result import Segment

type AudioSource = Callable[[Path], AbstractContextManager[ByteSource]]
type Loader = Callable[[Request], Callable[[Window], Segment]]
type Publisher = Callable[[Request, Sequence[Segment]], None]

# Shown after a transcript that was made with --skip-damaged is published.
SKIPPED_NOTICE: str = (
    "damaged parts of the recording may be missing from the transcript, and "
    "later times may be slightly early; check that it reaches the end"
)


def transcribe(
    request: Request,
    *,
    open_audio: AudioSource,
    load: Loader,
    publish: Publisher,
    notify: Callable[[str], None],
) -> None:
    """Transcribe the whole recording, then publish it once.

    Nothing is published if any step raises. Progress goes to notify and never
    includes what was said.
    """
    recognize = load(request)
    segments: list[Segment] = []
    with open_audio(request.recording) as audio:
        for window in windows(audio):
            segments.append(recognize(window))
            notify(f"transcribed {window.span}")
    publish(request, segments)
    if request.skip_damaged:
        notify(SKIPPED_NOTICE)
