#!/usr/bin/env python3
# Purpose: prove that only complete transcripts are published.
# Usage: make test
"""Run the workflow with generated audio and a stand-in for Nano."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from transcribe_it.chunks import MAX_SAMPLES, Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.publish import publish
from transcribe_it.request import Request
from transcribe_it.result import Segment
from transcribe_it.workflow import SKIPPED_NOTICE, transcribe

LONG_AUDIO = np.ones(MAX_SAMPLES + 1, dtype=np.float32).tobytes()


class FailingAtEnd(BytesIO):
    """Audio whose decoder turns out to have failed."""

    def read(self, size: int | None = -1, /) -> bytes:
        """Return data as usual, but raise at the end."""
        data = super().read(size)
        if not data:
            raise TranscriptionError("decoder failed")
        return data


def audio(source: BytesIO) -> Callable[[Path], AbstractContextManager[BytesIO]]:
    """Return a function that opens source for any recording."""
    return lambda recording: nullcontext(source)


def load_fake(request: Request) -> Callable[[Window], Segment]:
    """Return a recognizer that says where each window starts."""
    return lambda window: Segment(f"from {window.start_sample}.", ())


def test_windows_are_published_together_in_order(job: Request) -> None:
    messages: list[str] = []
    transcribe(
        job,
        open_audio=audio(BytesIO(LONG_AUDIO)),
        load=load_fake,
        publish=publish,
        notify=messages.append,
    )
    assert job.output.read_text() == "from 0. from 480000.\n"
    assert messages == ["transcribed 0.0-30.0 s", "transcribed 30.0-35.0 s"]


@pytest.mark.parametrize("skip_damaged", [False, True])
def test_nothing_is_published_if_decoding_fails_later(
    job: Request, skip_damaged: bool
) -> None:
    messages: list[str] = []
    with pytest.raises(TranscriptionError, match="decoder failed"):
        transcribe(
            replace(job, skip_damaged=skip_damaged),
            open_audio=audio(FailingAtEnd(LONG_AUDIO)),
            load=load_fake,
            publish=publish,
            notify=messages.append,
        )
    assert not job.output.exists()
    assert SKIPPED_NOTICE not in messages


@pytest.mark.parametrize("skip_damaged", [False, True])
def test_skipping_damage_is_announced_after_publishing(
    job: Request, skip_damaged: bool
) -> None:
    messages: list[str] = []
    transcribe(
        replace(job, skip_damaged=skip_damaged),
        open_audio=audio(BytesIO(LONG_AUDIO)),
        load=load_fake,
        publish=publish,
        notify=messages.append,
    )
    assert job.output.exists()
    assert (messages[-1] == SKIPPED_NOTICE) is skip_damaged
