#!/usr/bin/env python3
# Purpose: prove that splitting loses nothing and cuts at the quietest moment.
# Usage: make test
"""Split generated audio."""

from io import BytesIO

import numpy as np
import pytest
from numpy.typing import NDArray

from transcribe_it.chunks import MAX_SAMPLES, windows
from transcribe_it.errors import TranscriptionError


class ShortReads(BytesIO):
    """A stream that returns awkwardly small, unaligned blocks."""

    def read(self, size: int | None = -1, /) -> bytes:
        """Return at most 99,999 bytes."""
        return super().read(min(99_999, 99_999 if size is None else size))


def noise(count: int) -> NDArray[np.float32]:
    """Return reproducible audio with no quiet moments."""
    signs = np.random.default_rng(0).choice([-1.0, 1.0], count)
    return (signs * np.linspace(0.5, 1.0, count)).astype(np.float32)


def test_shortest_usable_recording() -> None:
    (window,) = windows(BytesIO(noise(320).tobytes()))
    assert window.samples.size == 320


@pytest.mark.parametrize("count", [0, 319])
def test_too_short_recording_is_rejected(count: int) -> None:
    with pytest.raises(TranscriptionError, match="no usable audio"):
        list(windows(BytesIO(noise(count).tobytes())))


def test_partial_sample_is_rejected() -> None:
    with pytest.raises(TranscriptionError, match="middle of a sample"):
        list(windows(BytesIO(noise(400).tobytes()[:-1])))


def test_exactly_35_seconds_is_not_split() -> None:
    assert len(list(windows(BytesIO(noise(MAX_SAMPLES).tobytes())))) == 1


def test_one_more_sample_splits_at_the_first_quietest_stretch() -> None:
    samples = noise(MAX_SAMPLES + 1)
    samples[499_200:500_800] = 0
    samples[520_000:521_600] = 0
    first, second = windows(BytesIO(samples.tobytes()))
    assert (first.start_sample, first.samples.size) == (0, 499_200)
    assert (second.start_sample, second.samples.size) == (499_200, 60_801)


def test_stretch_ending_at_35_seconds_is_not_considered() -> None:
    samples = noise(MAX_SAMPLES + 1)
    samples[558_400:560_000] = 0
    first, _ = windows(BytesIO(samples.tobytes()))
    assert first.samples.size == 480_000


def test_long_recording_is_kept_whole_and_in_order() -> None:
    samples = noise(MAX_SAMPLES * 3 + 123)
    parts = list(windows(ShortReads(samples.tobytes())))
    sizes = [part.samples.size for part in parts]
    assert np.array_equal(np.concatenate([part.samples for part in parts]), samples)
    assert [part.start_sample for part in parts] == [
        sum(sizes[:index]) for index in range(len(sizes))
    ]
    assert max(sizes) <= MAX_SAMPLES
