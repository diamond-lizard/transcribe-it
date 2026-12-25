#!/usr/bin/env python3
# Purpose: load Nano once, from local files only.
# Usage: from transcribe_it.nano import load_nano
"""Device choice and model loading."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from transcribe_it.assets import require_model
from transcribe_it.chunks import Window
from transcribe_it.errors import TranscriptionError
from transcribe_it.request import DeviceChoice, Request
from transcribe_it.result import Segment

type Device = Literal["cpu", "cuda"]

# What to try when a device fails.
REMEDIES: dict[Device, str] = {
    "cuda": "try --device cpu",
    "cpu": "free some memory and try again",
}


def select_device(choice: DeviceChoice, cuda_available: bool) -> Device:
    """Return the device to use, never overriding an explicit choice."""
    if choice == "cpu":
        return "cpu"
    if cuda_available:
        return "cuda"
    if choice == "cuda":
        raise TranscriptionError(f"no usable GPU was found; {REMEDIES['cuda']}")
    return "cpu"


def load_nano(
    request: Request, directory: Path, notify: Callable[[str], None]
) -> Callable[[Window], Segment]:
    """Load the model in directory and return a function that transcribes.

    Reports the device through notify. Both loading and the returned function
    raise TranscriptionError if the device fails.
    """
    require_model(directory)
    # These take seconds to import, so check everything cheaper first.
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from transcribe_it.recognize import recognize

    device = select_device(request.device, torch.cuda.is_available())
    if device == "cpu" and request.device == "auto":
        notify("no usable GPU was found, so this will be slower")
    notify(f"loading Nano on {device}")
    local = {"local_files_only": True, "trust_remote_code": False}
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        processor = AutoProcessor.from_pretrained(directory, **local)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            directory, dtype=dtype, use_safetensors=True, **local
        )
        model = model.to(device).eval()
    except (OSError, RuntimeError, ValueError) as error:
        raise TranscriptionError(
            f"could not load Nano on {device}; {REMEDIES[device]}"
        ) from error

    def recognize_window(window: Window) -> Segment:
        """Transcribe one window, naming it if the device fails."""
        try:
            return recognize(processor, model, request, notify, window)
        except RuntimeError as error:
            raise TranscriptionError(
                f"Nano failed on {device} at {window.span}; {REMEDIES[device]}"
            ) from error

    return recognize_window
