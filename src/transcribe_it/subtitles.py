#!/usr/bin/env python3
# Purpose: group timed words into readable subtitles.
# Usage: from transcribe_it.subtitles import cues
"""Subtitle grouping.

A subtitle holds at most 42 characters and 6 seconds, with two exceptions: a
single word that is longer than that, and a segment whose words can't be found
in its text, which becomes one subtitle so that no text is lost.
"""

import re
from collections.abc import Sequence
from itertools import pairwise

from transcribe_it.result import Segment, Word

MAX_CHARACTERS: int = 42
MAX_DURATION_MS: int = 6_000

# A silence this long always starts a new subtitle.
MIN_GAP_MS: int = 1_000


def _word_starts(segment: Segment) -> list[int] | None:
    """Return where each word starts in the text, or None if one is absent."""
    starts: list[int] = []
    cursor = 0
    for word in segment.words:
        label = word.text.strip()
        start = segment.text.find(label, cursor)
        if start < 0:
            return None
        starts.append(start)
        cursor = start + len(label)
    return starts


def _with_punctuation(segment: Segment) -> list[Word]:
    """Return the timed words carrying all of the segment's original text.

    Nano's word timings leave out separate punctuation, so each word is given
    the text up to the next one. There must be at least one word.
    """
    first, last = segment.words[0], segment.words[-1]
    starts = _word_starts(segment)
    if starts is None:
        return [Word(segment.text, first.start_ms, last.end_ms)]
    bounds = [0, *starts[1:], len(segment.text)]
    return [
        Word(segment.text[start:end], word.start_ms, word.end_ms)
        for word, (start, end) in zip(segment.words, pairwise(bounds), strict=True)
    ]


def _merge(words: Sequence[Word]) -> Word:
    """Return consecutive words as one subtitle on a single line."""
    text = re.sub(r"\s*[\r\n]\s*", " ", "".join(word.text for word in words).strip())
    return Word(text, words[0].start_ms, words[-1].end_ms)


def _fits(cue: Sequence[Word], word: Word) -> bool:
    """Return whether word can be added to the subtitle being built."""
    merged = _merge([*cue, word])
    return (
        len(merged.text) <= MAX_CHARACTERS
        and merged.end_ms - merged.start_ms <= MAX_DURATION_MS
        and word.start_ms - cue[-1].end_ms < MIN_GAP_MS
    )


def cues(segment: Segment) -> list[Word]:
    """Return the segment's subtitles, or none if nothing in it was timed."""
    if not segment.words:
        return []
    groups: list[list[Word]] = []
    for word in _with_punctuation(segment):
        if groups and _fits(groups[-1], word):
            groups[-1].append(word)
        else:
            groups.append([word])
    return [_merge(group) for group in groups]
