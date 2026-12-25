#!/usr/bin/env python3
# Purpose: prove that our splitting matches the installed Transformers.
# Usage: make test-gpu
"""Compare split points on generated audio. Needs no model or GPU."""

from io import BytesIO

import numpy as np
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from transcribe_it.chunks import SAMPLE_RATE, windows

# The number of samples in each of Nano's 10 ms frames.
FRAME_SAMPLES = 160


def test_windows_match_transformers() -> None:
    samples = np.random.default_rng(0).normal(0, 0.1, 100 * SAMPLE_RATE)
    samples = samples.astype(np.float32)
    # Quiet moments at 32.5 s, and at 31 s after that.
    for second in (32.5, 63.5):
        start = int(second * SAMPLE_RATE)
        samples[start : start + 1_600] *= 0.01
    ours = [window.samples.size for window in windows(BytesIO(samples.tobytes()))]
    features = CohereAsrFeatureExtractor()(
        samples, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )
    theirs = features["attention_mask"].sum(-1).tolist()
    assert ours[:2] == [int(32.5 * SAMPLE_RATE), 31 * SAMPLE_RATE]
    assert [size // FRAME_SAMPLES for size in ours] == theirs
