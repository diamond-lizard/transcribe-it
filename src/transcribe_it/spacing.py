#!/usr/bin/env python3
# Purpose: join text correctly for languages with and without spaces.
# Usage: from transcribe_it.spacing import join_texts
"""Spacing rules matching Nano's own processor."""

import unicodedata
from collections.abc import Sequence
from itertools import pairwise

# Supported languages that are written without spaces between words.
UNSPACED_LANGUAGES: frozenset[str] = frozenset({"ja", "zh"})

# Inclusive code point ranges of Chinese characters and Japanese kana, as in
# transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py.
UNSPACED_RANGES: tuple[tuple[int, int], ...] = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF66, 0xFF9F),
)


def _is_unspaced_letter(char: str) -> bool:
    """Return whether char is a Chinese character or Japanese kana."""
    return any(first <= ord(char) <= last for first, last in UNSPACED_RANGES)


def is_unspaced(text: str, language: str | None) -> bool:
    """Return whether text is written without spaces.

    With no language given, that means most of its letters are Chinese or
    Japanese.
    """
    if language is not None:
        return language in UNSPACED_LANGUAGES
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(map(_is_unspaced_letter, letters)) > len(letters)


def _with_separator(before: str, text: str, language: str | None) -> str:
    """Return text, preceded by a space if it needs one after before."""
    if is_unspaced(before, language) and is_unspaced(text, language):
        return text
    return f" {text}"


def join_texts(texts: Sequence[str], language: str | None) -> str:
    """Return the nonblank texts joined as one, otherwise unchanged."""
    parts = [text.strip() for text in texts if text.strip()]
    rest = [_with_separator(before, text, language) for before, text in pairwise(parts)]
    return "".join(parts[:1] + rest)
