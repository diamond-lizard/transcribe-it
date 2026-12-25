#!/usr/bin/env python3
# Purpose: prove that subtitles are readable and never lose text.
# Usage: make test
"""Group timed words into subtitles."""

from transcribe_it.result import Segment, Word
from transcribe_it.srt import subtitles
from transcribe_it.subtitles import cues


def spoken(text: str, *times: tuple[int, int]) -> Segment:
    """Return a segment whose space-separated words have the given times."""
    labels = text.split()
    words = [Word(label, *time) for label, time in zip(labels, times, strict=True)]
    return Segment(text, tuple(words))


def test_file_format_continues_past_a_day() -> None:
    day = 24 * 60 * 60 * 1_000
    segments = [spoken("Hi.", (5, 1_500)), spoken("Bye.", (day, day + 61_001))]
    assert subtitles(segments) == (
        "1\n00:00:00,005 --> 00:00:01,500\nHi.\n"
        "\n"
        "2\n24:00:00,000 --> 24:01:01,001\nBye.\n"
    )


def test_length_limit_counts_spaces() -> None:
    fits = spoken(f"{'a' * 20} {'b' * 21}", (0, 100), (100, 200))
    too_long = spoken(f"{'a' * 20} {'b' * 22}", (0, 100), (100, 200))
    assert len(cues(fits)) == 1
    assert len(cues(too_long)) == 2


def test_duration_limit_is_six_seconds() -> None:
    assert len(cues(spoken("a b", (0, 3_000), (3_000, 6_000)))) == 1
    assert len(cues(spoken("a b", (0, 3_000), (3_000, 6_001)))) == 2


def test_one_second_of_silence_starts_a_new_cue() -> None:
    assert len(cues(spoken("a b", (0, 100), (1_099, 1_200)))) == 1
    assert len(cues(spoken("a b", (0, 100), (1_100, 1_200)))) == 2


def test_long_word_is_kept_whole() -> None:
    word = "x" * 50
    assert [cue.text for cue in cues(spoken(word, (0, 100)))] == [word]


def test_untimed_punctuation_is_kept() -> None:
    french = Segment("— Ça va ?", (Word("Ça", 0, 100), Word("va", 100, 200)))
    japanese = Segment("今日は。", (Word("今日", 0, 100), Word("は", 100, 200)))
    assert [cue.text for cue in cues(french)] == ["— Ça va ?"]
    assert [cue.text for cue in cues(japanese)] == ["今日は。"]


def test_unmatched_words_keep_the_whole_text_in_one_cue() -> None:
    text = "ﬁnally " * 10
    words = (Word("finally", 200, 400), Word("finally", 9_000, 9_500))
    assert cues(Segment(text, words)) == [Word(text.strip(), 200, 9_500)]


def test_punctuation_alone_makes_no_cue() -> None:
    assert cues(Segment("...", ())) == []


def test_line_breaks_cannot_split_a_cue() -> None:
    segment = Segment("a\n\nb", (Word("a", 0, 100), Word("b", 100, 200)))
    assert cues(segment) == [Word("a b", 0, 200)]
