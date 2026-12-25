#!/usr/bin/env python3
# Purpose: prove how Nano's answers and device choices are handled.
# Usage: make test
"""Recognize one window with stand-ins for Nano's processor and model."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from transcribe_it.chunks import Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.nano import load_nano, select_device
from transcribe_it.recognize import recognize
from transcribe_it.request import Request
from transcribe_it.result import Segment, Word

WINDOW = Window(0, np.zeros(16_000, dtype=np.float32))


class FakeInputs(dict[str, Any]):
    """Model inputs that are already on the right device."""

    def to(self, device: str, dtype: torch.dtype) -> "FakeInputs":
        """Return the same inputs."""
        return self


class FakeProcessor:
    """A processor for a model that always hears "Hi."."""

    def apply_transcription_request(self, audio: object, **options: Any) -> FakeInputs:
        """Return inputs with only the field that is used later."""
        return FakeInputs(attention_mask="mask")

    def decode(self, tokens: torch.Tensor, **options: Any) -> list[str]:
        """Return one text per row."""
        return ["Hi."] * len(tokens)

    def align_word_timestamps(self, texts: list[str], *_: Any, **__: Any) -> Any:
        """Return each text as one word from 0.1 s to 0.4 s."""
        chunk = {"text": texts[0], "timestamp": (0.1, 0.4)}
        return [{"chunks": [chunk], "unaligned_words": [], "alignment_error": None}]


class FakeModel:
    """A model that generates fixed tokens in the shape that Nano uses."""

    device = "cpu"
    dtype = torch.float32

    def __init__(self, *tokens: int) -> None:
        """Store the tokens to generate."""
        self.tokens = torch.tensor([tokens])

    def generate(self, *, return_alignment_logits: bool, **inputs: Any) -> Any:
        """Return bare tokens, or an object holding them if timing is wanted."""
        if not return_alignment_logits:
            return self.tokens
        return SimpleNamespace(sequences=self.tokens, alignment_logits=None)


def test_text_output_needs_no_timings(job: Request) -> None:
    segment = recognize(FakeProcessor(), FakeModel(9, 3), job, pytest.fail, WINDOW)
    assert segment == Segment("Hi.", ())


def test_other_outputs_are_timed(job: Request) -> None:
    timed = replace(job, output=Path("talk.json"))
    segment = recognize(FakeProcessor(), FakeModel(9, 3), timed, pytest.fail, WINDOW)
    assert segment == Segment("Hi.", (Word("Hi.", 100, 400),))


def test_unfinished_transcript_is_refused(job: Request) -> None:
    with pytest.raises(TranscriptionError, match=r"cut off at 0\.0-1\.0 s"):
        recognize(FakeProcessor(), FakeModel(9, 9), job, pytest.fail, WINDOW)


def test_device_choice() -> None:
    assert select_device("auto", cuda_available=True) == "cuda"
    assert select_device("auto", cuda_available=False) == "cpu"
    assert select_device("cpu", cuda_available=True) == "cpu"
    with pytest.raises(TranscriptionError, match="--device cpu"):
        select_device("cuda", cuda_available=False)


def test_missing_model_is_reported_before_loading(job: Request, tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="run make model"):
        load_nano(job, tmp_path / "nano", pytest.fail)
