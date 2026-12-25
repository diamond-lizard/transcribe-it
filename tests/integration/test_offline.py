#!/usr/bin/env python3
# Purpose: prove that the finished command works offline with the real model.
# Usage: make test-gpu, after make model
"""Transcribe a public sample. Never use a private recording here."""

import hashlib
import json
import re
import subprocess
from importlib.util import find_spec
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
COMMAND = ROOT / "bin" / "transcribe-it"
SAMPLE = ROOT / "scratch" / "sample.wav"
SAMPLE_DIGEST = "260c4a80ab6b991f0c0c4b65ebdb5ddcd211a8f7c915bc2fe207c14b71073751"
SAMPLE_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/"
    "resolve/main/fleurs_en_us_test_0346.wav"
)

# The end of the 29.3 s sample, rounded up.
SAMPLE_END_MS = 29_400


@pytest.fixture(scope="module")
def sample() -> Path:
    """Return the public sample, refusing any other file in its place."""
    if not SAMPLE.is_file():
        pytest.fail(f"download {SAMPLE_URL} to {SAMPLE}")
    digest = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    assert digest == SAMPLE_DIGEST, f"{SAMPLE} is not the public sample"
    return SAMPLE


def transcribe(command: Path, cwd: Path, *arguments: str) -> str:
    """Run the command, check that it doesn't show speech, return its stderr."""
    result = subprocess.run(
        [command, *arguments], cwd=cwd, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "" and "thermal" not in result.stderr
    return result.stderr


def test_only_the_declared_audio_libraries_are_installed() -> None:
    extra = [name for name in ("soundfile", "soxr", "accelerate") if find_spec(name)]
    if extra:
        pytest.skip(f"can't tell whether these are needed, as they exist: {extra}")


def test_gpu_json(sample: Path, tmp_path: Path) -> None:
    output = tmp_path / "clip.json"
    options = ["--language", "en", "--device", "cuda", "--output", str(output)]
    assert "on cuda" in transcribe(COMMAND, tmp_path, str(sample), *options)
    document = json.loads(output.read_text())
    words = document["words"]
    times = [time for word in words for time in (word["start_ms"], word["end_ms"])]
    assert document["text"].startswith("Their thermal behavior")
    assert document["text"].endswith("Flagstaff, Arizona.")
    assert (words[0]["text"], words[-1]["text"]) == ("Their", "Arizona.")
    assert times == sorted(times) and times[-1] <= SAMPLE_END_MS


def test_cpu_clean_text(sample: Path, tmp_path: Path) -> None:
    output = tmp_path / "clip.txt"
    options = ["--mode", "clean", "--device", "cpu", "--output", str(output)]
    assert "on cpu" in transcribe(COMMAND, tmp_path, str(sample), *options)
    assert output.read_text().startswith("Their thermal behavior")


def test_long_subtitles_through_symlinks(sample: Path, tmp_path: Path) -> None:
    (tmp_path / "first").symlink_to(COMMAND)
    (tmp_path / "second").symlink_to("first")
    cwd = tmp_path / "my talks"
    cwd.mkdir()
    twice = ["ffmpeg", "-v", "error", "-stream_loop", "1", "-i", str(sample)]
    subprocess.run([*twice, "-c", "copy", str(cwd / "long talk.wav")], check=True)
    transcribe(tmp_path / "second", cwd, "long talk.wav", "--output", "long talk.srt")
    content = (cwd / "long talk.srt").read_text()
    starts = re.findall(r"^(\d\d:\d\d:\d\d),\d{3} --> ", content, re.MULTILINE)
    assert content.startswith("1\n00:00:0") and content.count("Flagstaff") == 2
    assert starts == sorted(starts) and starts[-1] > "00:00:35"
    assert {path.name for path in cwd.iterdir()} == {"long talk.wav", "long talk.srt"}
