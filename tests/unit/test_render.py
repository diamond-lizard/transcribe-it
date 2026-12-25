#!/usr/bin/env python3
# Purpose: pin the exact contents of text and JSON output.
# Usage: make test
"""Render small transcripts."""

import json

import pytest

from transcribe_it.render import render
from transcribe_it.result import Segment, Word


def untimed(*texts: str) -> list[Segment]:
    """Return one untimed segment per text."""
    return [Segment(text, ()) for text in texts]


@pytest.mark.parametrize(
    ("texts", "language", "expected"),
    [
        (("Hello there. ", "", " Bye."), "en", "Hello there. Bye.\n"),
        (("今日は。", "晴れです。"), "ja", "今日は。晴れです。\n"),
        (("今日は。", "晴れです。"), None, "今日は。晴れです。\n"),
        (("今日は。", "Hello."), None, "今日は。 Hello.\n"),
        (("안녕하세요.", "네."), None, "안녕하세요. 네.\n"),
    ],
)
def test_text_is_joined_as_its_language_is_written(
    texts: tuple[str, ...], language: str | None, expected: str
) -> None:
    assert render(untimed(*texts), ".txt", language) == expected


def test_json_has_text_and_millisecond_timings() -> None:
    segments = [Segment("Café.", (Word("Café.", 980, 1140),))]
    assert render(segments, ".json", "fr") == (
        '{"text":"Café.","words":[{"text":"Café.","start_ms":980,"end_ms":1140}]}\n'
    )


def test_json_keeps_words_of_all_segments_in_order() -> None:
    segments = [
        Segment("One", (Word("One", 0, 100),)),
        Segment("two.", (Word("two.", 31_000, 31_200),)),
    ]
    document = json.loads(render(segments, ".json", "en"))
    assert document["text"] == "One two."
    assert [word["start_ms"] for word in document["words"]] == [0, 31_000]


def test_no_speech_gives_valid_empty_output() -> None:
    assert render(untimed(""), ".txt", None) == ""
    assert render(untimed(""), ".srt", None) == ""
    assert render(untimed(""), ".json", None) == '{"text":"","words":[]}\n'
