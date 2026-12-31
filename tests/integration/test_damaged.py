#!/usr/bin/env python3
# Purpose: prove what the real ffmpeg does with a damaged recording.
# Usage: make test-gpu. These tests need ffmpeg, but no GPU or model.
"""Decode a generated tone, before and after damaging it."""

import subprocess
from pathlib import Path

import pytest

from transcribe_it.audio import open_audio
from transcribe_it.errors import TranscriptionError

SECONDS = 20

# Bytes that 16 kHz mono 32-bit floats take per second.
BYTES_PER_SECOND = 64_000


@pytest.fixture(scope="module")
def tone() -> bytes:
    """Return an MP2 tone, which ffmpeg can encode without extra libraries."""
    source = ["-f", "lavfi", "-i", f"sine=duration={SECONDS}:sample_rate=48000"]
    target = ["-ac", "2", "-c:a", "mp2", "-b:a", "192k", "-f", "mp2", "pipe:1"]
    command = ["ffmpeg", "-v", "error", *source, *target]
    return subprocess.run(command, capture_output=True, check=True).stdout


def damaged(data: bytes) -> bytes:
    """Return data with stray bytes before a frame near the middle."""
    # At 48 kHz every frame has the same header as the first one.
    middle = data.index(data[:4], len(data) // 2)
    return data[:middle] + b"\x01" * 40 + data[middle:]


def decode(recording: Path, *, skip_damaged: bool) -> bytes:
    """Return all the audio that open_audio gives for recording."""
    with open_audio(recording, skip_damaged=skip_damaged) as audio:
        return b"".join(iter(lambda: audio.read(BYTES_PER_SECOND), b""))


def write(directory: Path, data: bytes) -> Path:
    """Save data as a recording in directory."""
    recording = directory / "tone.mp2"
    recording.write_bytes(data)
    return recording


def test_healthy_audio_decodes_the_same_either_way(tone: bytes, tmp_path: Path) -> None:
    recording = write(tmp_path, tone)
    strict = decode(recording, skip_damaged=False)
    assert len(strict) >= SECONDS * BYTES_PER_SECOND
    assert decode(recording, skip_damaged=True) == strict


def test_damage_is_a_failure_by_default(tone: bytes, tmp_path: Path) -> None:
    recording = write(tmp_path, damaged(tone))
    with pytest.raises(TranscriptionError, match="--skip-damaged"):
        decode(recording, skip_damaged=False)


def test_damage_can_be_skipped(tone: bytes, tmp_path: Path) -> None:
    recording = write(tmp_path, damaged(tone))
    audio = decode(recording, skip_damaged=True)
    # Only the frames next to the damage may be lost.
    assert len(audio) >= (SECONDS - 1) * BYTES_PER_SECOND
