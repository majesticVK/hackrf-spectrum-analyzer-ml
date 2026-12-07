"""Passive, threshold-based candidate-region detection.

Detection answers only: "where is energy unusually high compared with the
current noise floor?" It does not classify a transmitter, identify a device,
or decode any communications. Classification would require separate features,
models, and ground-truth assumptions; a region above a threshold alone is not
evidence of any particular source.

The threshold trades sensitivity against false positives. A low threshold can
turn random noise fluctuations into regions, while a high threshold can miss
weak signals. This engine estimates the floor with the median spectrum value,
which resists isolated strong peaks, then keeps contiguous bins above
``noise_floor + threshold``. A configurable minimum bandwidth filters very
narrow regions that are often noise spikes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectedSignal:
    """One passive candidate energy region, described in frequency offsets."""

    start_frequency_hz: float
    end_frequency_hz: float
    center_frequency_hz: float
    bandwidth_hz: float
    peak_power_db: float


class SignalDetectionEngine:
    """Find contiguous spectrum regions above a robust noise-relative threshold."""

    def __init__(
        self,
        detection_threshold_db: float = 6.0,
        minimum_bandwidth_hz: float = 0.0,
    ) -> None:
        if detection_threshold_db < 0.0:
            raise ValueError("detection_threshold_db cannot be negative.")
        if minimum_bandwidth_hz < 0.0:
            raise ValueError("minimum_bandwidth_hz cannot be negative.")
        self.detection_threshold_db = float(detection_threshold_db)
        self.minimum_bandwidth_hz = float(minimum_bandwidth_hz)

    def estimate_noise_floor(self, power_spectrum_db: np.ndarray) -> float:
        """Return the median dB level, robust against a minority of strong bins."""

        raw_power = np.asarray(power_spectrum_db)
        if raw_power.ndim != 1 or raw_power.size == 0:
            raise ValueError("power_spectrum_db must be a non-empty one-dimensional array.")
        if np.iscomplexobj(raw_power):
            raise ValueError("power_spectrum_db must contain real dB values.")
        power_db = raw_power.astype(np.float64)
        if not np.all(np.isfinite(power_db)):
            raise ValueError("power_spectrum_db must contain only finite values.")
        return float(np.median(power_db))

    def detect(
        self, frequency_offsets_hz: np.ndarray, power_spectrum_db: np.ndarray
    ) -> list[DetectedSignal]:
        """Return all above-threshold candidate regions, ordered by frequency.

        Start and end frequencies are the outer *bin edges*, not merely bin
        centres. Therefore one accepted FFT bin has a bandwidth equal to one
        frequency-bin spacing. Adjacent/overlapping above-threshold signals are
        intentionally one region; separating them needs a different, more
        assumption-heavy peak-deblending algorithm.
        """

        frequencies, power_db = self._validate_spectrum(frequency_offsets_hz, power_spectrum_db)
        noise_floor_db = self.estimate_noise_floor(power_db)
        threshold_db = noise_floor_db + self.detection_threshold_db
        above_threshold = power_db >= threshold_db
        bin_width_hz = float(np.median(np.diff(frequencies)))

        detections: list[DetectedSignal] = []
        for first_index, last_index in self._contiguous_regions(above_threshold):
            start_hz = float(frequencies[first_index] - bin_width_hz / 2.0)
            end_hz = float(frequencies[last_index] + bin_width_hz / 2.0)
            bandwidth_hz = end_hz - start_hz
            if bandwidth_hz < self.minimum_bandwidth_hz:
                continue

            region_power_db = power_db[first_index : last_index + 1]
            detections.append(
                DetectedSignal(
                    start_frequency_hz=start_hz,
                    end_frequency_hz=end_hz,
                    center_frequency_hz=(start_hz + end_hz) / 2.0,
                    bandwidth_hz=bandwidth_hz,
                    peak_power_db=float(np.max(region_power_db)),
                )
            )
        return detections

    @staticmethod
    def _contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
        """Convert a Boolean bin mask into inclusive (first, last) index pairs."""

        indices = np.flatnonzero(mask)
        if indices.size == 0:
            return []
        split_points = np.where(np.diff(indices) > 1)[0] + 1
        groups = np.split(indices, split_points)
        return [(int(group[0]), int(group[-1])) for group in groups]

    @staticmethod
    def _validate_spectrum(
        frequency_offsets_hz: np.ndarray, power_spectrum_db: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_frequencies = np.asarray(frequency_offsets_hz)
        raw_power = np.asarray(power_spectrum_db)
        if raw_frequencies.ndim != 1 or raw_power.ndim != 1:
            raise ValueError("frequency_offsets_hz and power_spectrum_db must be one-dimensional.")
        if raw_frequencies.size < 2:
            raise ValueError("at least two frequency bins are required for detection.")
        if raw_frequencies.size != raw_power.size:
            raise ValueError("frequency_offsets_hz and power_spectrum_db must have matching lengths.")
        if np.iscomplexobj(raw_frequencies) or np.iscomplexobj(raw_power):
            raise ValueError("frequency and power values must be real.")
        frequencies = raw_frequencies.astype(np.float64)
        power_db = raw_power.astype(np.float64)
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(power_db)):
            raise ValueError("frequency and power values must be finite.")
        if not np.all(np.diff(frequencies) > 0.0):
            raise ValueError("frequency_offsets_hz must be strictly increasing.")
        return frequencies, power_db
