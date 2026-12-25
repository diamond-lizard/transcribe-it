#!/usr/bin/env python3
# Purpose: transcribe one window of audio with a loaded Nano model.
# Usage: from transcribe_it.recognize import recognize
"""The calls into Nano's processor and model."""

from collections.abc import Callable
from typing import Any

import torch

from transcribe_it.alignment import timed_words
from transcribe_it.chunks import Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.request import Request
from transcribe_it.result import Segment

# The token with which Nano ends a finished transcript.
END_OF_TEXT: int = 3


def recognize(
    processor: Any,
    model: Any,
    request: Request,
    notify: Callable[[str], None],
    window: Window,
) -> Segment:
    """Return the text of one window, timed unless the output is plain text.

    processor and model are Transformers objects, which have no useful types.
    Raises TranscriptionError if Nano ran out of room before finishing.
    """
    timed = request.suffix != ".txt"
    with torch.inference_mode():
        inputs = processor.apply_transcription_request(
            window.samples, language=request.language, transcript_mode=request.mode
        ).to(model.device, dtype=model.dtype)
        outputs = model.generate(**inputs, return_alignment_logits=timed)
        tokens = outputs.sequences if timed else outputs
        if END_OF_TEXT not in tokens[0].tolist():
            raise TranscriptionError(
                f"the transcript was cut off at {window.span}; "
                "split that part into shorter recordings"
            )
        texts: list[str] = processor.decode(tokens, skip_special_tokens=True)
        if not timed:
            return Segment(texts[0], ())
        (aligned,) = processor.align_word_timestamps(
            texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=request.language,
        )
    return Segment(texts[0], timed_words(aligned, texts[0], window, notify))
