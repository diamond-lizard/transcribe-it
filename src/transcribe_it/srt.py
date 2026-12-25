#!/usr/bin/env python3
# Purpose: write subtitles in the SubRip (.srt) format.
# Usage: from transcribe_it.srt import subtitles
"""The contents of a subtitle file."""

from collections.abc import Sequence

from transcribe_it.result import Segment, Word
from transcribe_it.subtitles import cues


def _timestamp(milliseconds: int) -> str:
    """Return a time as HH:MM:SS,mmm, with hours continuing past 24."""
    seconds, fraction = divmod(milliseconds, 1_000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"


def _entry(number: int, cue: Word) -> str:
    """Return one numbered subtitle."""
    times = f"{_timestamp(cue.start_ms)} --> {_timestamp(cue.end_ms)}"
    return f"{number}\n{times}\n{cue.text}\n"


def subtitles(segments: Sequence[Segment]) -> str:
    """Return the contents of a subtitle file, empty if there is no speech."""
    every_cue = (cue for segment in segments for cue in cues(segment))
    return "\n".join(_entry(number, cue) for number, cue in enumerate(every_cue, 1))
