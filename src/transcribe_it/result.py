#!/usr/bin/env python3
# Purpose: the transcript as plain data, independent of any library.
# Usage: from transcribe_it.result import Segment, Word
"""Transcript types shared by recognition and output."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    """A timed piece of text, in milliseconds from the recording's start."""

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Segment:
    """The text of one window of audio, with words only if they were timed."""

    text: str
    words: tuple[Word, ...]
