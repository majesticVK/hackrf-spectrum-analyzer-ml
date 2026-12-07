"""Common input contract for HackRF and future SDR IQ data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class IQFrame:
    """A block of complex baseband samples and the metadata needed to use it."""

    samples: NDArray[np.complex64]
    sample_rate_hz: float
    center_frequency_hz: float
    sample_index: int | None = None
    discontinuity: bool = False
    received_at_monotonic: float | None = None


@runtime_checkable
class DataSource(Protocol):
    """Provides consecutive complex IQ frames to DSP and GUI consumers.

    A future ``SDRSource`` should implement this same method.  FFT, waterfall,
    measurements, and GUI code should depend only on this protocol, never on a
    specific SDR library.
    """

    def read_samples(self, sample_count: int) -> IQFrame:
        """Return the next ``sample_count`` complex baseband samples."""

    def close(self) -> None:
        """Release source resources, if any."""
