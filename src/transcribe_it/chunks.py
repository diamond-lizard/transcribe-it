#!/usr/bin/env python3
# Purpose: split streamed audio at quiet moments into windows Nano can take.
# Usage: from transcribe_it.chunks import windows
"""Bounded-memory splitting, matching the pinned Transformers feature extractor.

See CohereAsrFeatureExtractor._find_split_point_energy in
transformers/models/cohere_asr/feature_extraction_cohere_asr.py.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from transcribe_it.errors import TranscriptionError

SAMPLE_RATE: int = 16_000
SAMPLE_BYTES: int = 4

# Nano's longest input, 35 s, and where the search for a split starts, 30 s.
MAX_SAMPLES: int = 35 * SAMPLE_RATE
SEARCH_START: int = 30 * SAMPLE_RATE

# The search compares this many stretches of 0.1 s. The one that ends at
# exactly 35 s is left out, as in Transformers.
STRETCH_SAMPLES: int = 1_600
STRETCHES: int = 49

# Nano needs two 10 ms frames to normalize its input.
MIN_SAMPLES: int = 320


class ByteSource(Protocol):
    """Anything that can be read as a stream of bytes."""

    def read(self, size: int, /) -> bytes:
        """Return up to size bytes, or none at the end."""


@dataclass(frozen=True, eq=False)
class Window:
    """Consecutive samples and their position in the recording."""

    start_sample: int
    samples: NDArray[np.float32]

    @property
    def span(self) -> str:
        """Return the window's position for messages, such as "30.0-61.2 s"."""
        end_sample = self.start_sample + self.samples.size
        return f"{self.start_sample / SAMPLE_RATE:.1f}-{end_sample / SAMPLE_RATE:.1f} s"


def _read_samples(source: ByteSource, count: int) -> NDArray[np.float32]:
    """Return the next count samples, or fewer only at the end."""
    wanted = count * SAMPLE_BYTES
    data = bytearray()
    while len(data) < wanted and (block := source.read(wanted - len(data))):
        data += block
    if len(data) % SAMPLE_BYTES:
        raise TranscriptionError("the decoded audio ended in the middle of a sample")
    return np.frombuffer(data, dtype=np.float32)


def _split_point(samples: NDArray[np.float32]) -> int:
    """Return where the first quietest stretch between 30 s and 35 s starts."""
    end = SEARCH_START + STRETCHES * STRETCH_SAMPLES
    stretches = samples[SEARCH_START:end].reshape(STRETCHES, STRETCH_SAMPLES)
    energies = np.mean(np.square(stretches), axis=1, dtype=np.float64)
    return SEARCH_START + int(energies.argmin()) * STRETCH_SAMPLES


def windows(source: ByteSource) -> Iterator[Window]:
    """Yield the whole recording in order, with nothing repeated or left out."""
    # One sample more than fits shows whether the recording goes on.
    capacity = MAX_SAMPLES + 1
    start = 0
    samples = _read_samples(source, capacity)
    if samples.size < MIN_SAMPLES:
        raise TranscriptionError("the recording has no usable audio")
    while samples.size > MAX_SAMPLES:
        split = _split_point(samples)
        yield Window(start, samples[:split])
        start += split
        rest = samples[split:]
        samples = np.concatenate([rest, _read_samples(source, capacity - rest.size)])
    yield Window(start, samples)
