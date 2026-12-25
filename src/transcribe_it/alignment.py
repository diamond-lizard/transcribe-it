#!/usr/bin/env python3
# Purpose: check Nano's word timings and place them in the whole recording.
# Usage: from transcribe_it.alignment import timed_words
"""Conversion of one window's timings to typed words."""

from collections.abc import Callable, Mapping
from itertools import pairwise
from typing import Any

from transcribe_it.chunks import SAMPLE_RATE, Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.result import Word

SAMPLES_PER_MS: int = SAMPLE_RATE // 1_000


def _to_word(chunk: Mapping[str, Any]) -> Word:
    """Return one timing as a word, relative to its window.

    Raises ValueError or OverflowError if a time is not a finite number.
    """
    start, end = chunk["timestamp"]
    return Word(str(chunk["text"]), round(start * 1_000), round(end * 1_000))


def _in_order(words: tuple[Word, ...], duration_ms: int) -> bool:
    """Return whether the words are inside the window and don't overlap."""
    inside = all(0 <= word.start_ms < word.end_ms <= duration_ms for word in words)
    return inside and all(a.end_ms <= b.start_ms for a, b in pairwise(words))


def _checked_words(
    aligned: Mapping[str, Any], text: str, window: Window
) -> tuple[Word, ...]:
    """Return the window's words, or raise ValueError if any timing is bad."""
    words = tuple(_to_word(chunk) for chunk in aligned["chunks"])
    has_speech = any(char.isalnum() for char in text)
    if aligned["unaligned_words"] or (has_speech and not words):
        raise ValueError("some words have no timing")
    if not _in_order(words, window.samples.size // SAMPLES_PER_MS):
        raise ValueError("the timings are out of order")
    return words


def timed_words(
    aligned: Mapping[str, Any],
    text: str,
    window: Window,
    notify: Callable[[str], None],
) -> tuple[Word, ...]:
    """Return the words of text, timed from the start of the recording.

    aligned is one result of Nano's align_word_timestamps. Warns through notify
    if the timings are coarser than usual, and raises TranscriptionError if any
    are missing or impossible. Text without letters or digits has no words.
    """
    try:
        words = _checked_words(aligned, text, window)
    except (ValueError, OverflowError) as error:
        raise TranscriptionError(
            f"could not time every word at {window.span}; "
            "a .txt output doesn't need timings"
        ) from error
    if aligned["alignment_error"]:
        notify(f"word timings are less precise at {window.span}")
    offset = window.start_sample // SAMPLES_PER_MS
    return tuple(
        Word(word.text, offset + word.start_ms, offset + word.end_ms) for word in words
    )
