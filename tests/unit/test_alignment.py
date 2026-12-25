#!/usr/bin/env python3
# Purpose: prove that word timings are placed correctly or refused.
# Usage: make test
"""Convert results shaped like those of align_word_timestamps."""

import math
from typing import Any

import numpy as np
import pytest

from transcribe_it.alignment import timed_words
from transcribe_it.chunks import Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.result import Word

# Two seconds of audio that start 30.1 seconds into the recording.
WINDOW = Window(481_600, np.zeros(32_000, dtype=np.float32))


def result(*chunks: tuple[str, float, float], **changes: Any) -> dict[str, Any]:
    """Return an alignment result with the given words and other changes."""
    timings = [{"text": text, "timestamp": (a, b)} for text, a, b in chunks]
    return {
        "chunks": timings,
        "unaligned_words": [],
        "alignment_error": None,
        **changes,
    }


def test_times_count_from_the_start_of_the_recording() -> None:
    aligned = result(("Hello", 0.98, 1.14), ("you.", 1.14, 2.0))
    assert timed_words(aligned, "Hello you.", WINDOW, pytest.fail) == (
        Word("Hello", 31_080, 31_240),
        Word("you.", 31_240, 32_100),
    )


@pytest.mark.parametrize("text", ["", "...", "— ?"])
def test_text_without_letters_needs_no_timings(text: str) -> None:
    assert timed_words(result(), text, WINDOW, pytest.fail) == ()


@pytest.mark.parametrize(
    "aligned",
    [
        result(),
        result(("Hi", 0.1, 0.2), unaligned_words=[{"text": "you", "index": 1}]),
        result(("Hi", 0.2, 0.2)),
        result(("Hi", -0.1, 0.2)),
        result(("Hi", 1.9, 2.1)),
        result(("Hi", 0.1, 0.5), ("you", 0.4, 0.6)),
        result(("Hi", math.nan, 0.2)),
        result(("Hi", 0.1, math.inf)),
    ],
)
def test_bad_timings_are_refused_without_quoting_speech(
    aligned: dict[str, Any],
) -> None:
    with pytest.raises(TranscriptionError) as caught:
        timed_words(aligned, "Hi you", WINDOW, pytest.fail)
    assert "30.1-32.1 s" in str(caught.value)
    assert ".txt" in str(caught.value)
    assert "Hi" not in str(caught.value)


def test_coarser_timings_are_kept_with_a_warning() -> None:
    warnings: list[str] = []
    aligned = result(("Hi", 0.1, 0.2), alignment_error="Infeasible placement")
    words = timed_words(aligned, "Hi", WINDOW, warnings.append)
    assert words == (Word("Hi", 30_200, 30_300),)
    assert len(warnings) == 1 and "less precise" in warnings[0]
