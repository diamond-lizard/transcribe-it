#!/usr/bin/env python3
# Purpose: turn a transcript into the contents of an output file.
# Usage: from transcribe_it.render import render
"""Plain text, subtitle and JSON output as strings."""

import json
from collections.abc import Sequence
from dataclasses import asdict

from transcribe_it.result import Segment
from transcribe_it.spacing import join_texts
from transcribe_it.srt import subtitles


def _plain_text(segments: Sequence[Segment], language: str | None) -> str:
    """Return the whole text on one line, or nothing if there is no speech."""
    text = join_texts([segment.text for segment in segments], language)
    return f"{text}\n" if text else ""


def _json(segments: Sequence[Segment], language: str | None) -> str:
    """Return the text and its timed words as one line of JSON."""
    document = {
        "text": join_texts([segment.text for segment in segments], language),
        "words": [asdict(word) for segment in segments for word in segment.words],
    }
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n"


def render(segments: Sequence[Segment], suffix: str, language: str | None) -> str:
    """Return the contents of a .txt, .srt or .json file."""
    if suffix == ".srt":
        return subtitles(segments)
    if suffix == ".json":
        return _json(segments, language)
    return _plain_text(segments, language)
