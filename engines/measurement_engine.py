"""GUI-independent measurements derived from one FFT power spectrum.

Assumptions
-----------
The input power values are dB values for individual FFT bins, as returned by
``FFTSpectrumEngine``. dB is logarithmic, so power sums (occupied and channel
power) are calculated after converting with ``P_linear = 10 ** (P_dB / 10)``.
For coherent-gain FFT spectra, pass the FFT engine's ``enbw_bins`` to correct
channel sums for the selected window. The default 1.0 assumes per-bin power.

The noise-floor estimate is the median bin power. A median is robust to a
small number of strong tones because changing a few extreme values cannot move
the middle value. This assumes less than half the captured bins contain strong
signals; for a spectrum mostly filled by a wide signal, no simple single-frame
noise estimator is reliable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpectrumMeasurements:
    """Measurements from one spectrum; signal fields are None if none is detected."""

    peak_frequency_hz: float
    peak_power_db: float
    noise_floor_db: float
    snr_db: float | None
    signal_detected: bool
    occupied_bandwidth_hz: float | None
    channel_power_db: float | None
    frequency_span_hz: float


class MeasurementEngine:
    """Calculate understandable spectrum measurements without GUI dependencies."""

    def __init__(
        self,
        occupied_power_percent: float = 0.99,
        detection_threshold_db: float = 6.0,
        enbw_bins: float = 1.0,
    ) -> None:
        if not 0.0 < occupied_power_percent <= 1.0:
            raise ValueError("occupied_power_percent must be greater than zero and at most one.")
        if detection_threshold_db < 0.0:
            raise ValueError("detection_threshold_db cannot be negative.")
        self.occupied_power_percent = float(occupied_power_percent)
        self.detection_threshold_db = float(detection_threshold_db)
        if not np.isfinite(enbw_bins) or enbw_bins <= 0:
            raise ValueError("enbw_bins must be finite and positive.")
        self.enbw_bins = float(enbw_bins)

    def measure(
        self,
        frequency_offsets_hz: np.ndarray,
        power_spectrum_db: np.ndarray,
        channel_region_hz: tuple[float, float] | None = None,
        peak_index: int | None = None,
    ) -> SpectrumMeasurements:
        """Return peak, floor, SNR, occupied bandwidth, channel power, and span.

        ``channel_region_hz`` is an inclusive ``(lower_hz, upper_hz)`` pair in
        the same offset coordinate system as ``frequency_offsets_hz``. Its
        returned power is the sum of all selected *per-bin* linear powers.
        ``None`` means no channel measurement was requested.
        """

        frequencies, power_db = self._validate_spectrum(frequency_offsets_hz, power_spectrum_db)
        linear_power = np.power(10.0, power_db / 10.0)

        # Reuse the caller's peak bin when supplied (the worker already found it),
        # otherwise locate it here. Guard against a stale/out-of-range index.
        if peak_index is None or not (0 <= peak_index < power_db.size):
            peak_index = int(np.argmax(power_db))
        peak_frequency_hz = float(frequencies[peak_index])
        peak_power_db = float(power_db[peak_index])
        noise_floor_db = float(np.median(power_db))
        peak_to_floor_db = peak_power_db - noise_floor_db
        signal_detected = peak_to_floor_db >= self.detection_threshold_db

        # Coherent-gain spectra spread a tone across the window main lobe.
        # Divide summed power by ENBW (bins) to recover integrated power.
        channel_power_db = self._channel_power_db(frequencies, linear_power / self.enbw_bins, channel_region_hz)
        frequency_span_hz = float(frequencies[-1] - frequencies[0])

        if not signal_detected:
            return SpectrumMeasurements(
                peak_frequency_hz=peak_frequency_hz,
                peak_power_db=peak_power_db,
                noise_floor_db=noise_floor_db,
                snr_db=None,
                signal_detected=False,
                occupied_bandwidth_hz=None,
                channel_power_db=channel_power_db,
                frequency_span_hz=frequency_span_hz,
            )

        # The median floor is removed in linear units. This prevents a broad
        # noise floor from being counted as part of the signal's bandwidth.
        noise_power = 10.0 ** (noise_floor_db / 10.0)
        excess_signal_power = np.maximum(linear_power - noise_power, 0.0)
        occupied_bandwidth_hz = self._occupied_bandwidth_hz(frequencies, excess_signal_power)

        return SpectrumMeasurements(
            peak_frequency_hz=peak_frequency_hz,
            peak_power_db=peak_power_db,
            noise_floor_db=noise_floor_db,
            # For a peak bin, SNR is its dB power minus the dB floor. The peak
            # has passed the configured detection threshold, so this is treated
            # as a signal-to-noise measurement rather than random variation.
            snr_db=float(peak_to_floor_db),
            signal_detected=True,
            occupied_bandwidth_hz=occupied_bandwidth_hz,
            channel_power_db=channel_power_db,
            frequency_span_hz=frequency_span_hz,
        )

    def _occupied_bandwidth_hz(
        self, frequencies: np.ndarray, signal_power: np.ndarray
    ) -> float | None:
        """Find the symmetric cumulative-power interval containing the target percent."""

        total_signal_power = float(np.sum(signal_power))
        if total_signal_power <= 0.0:
            return None

        # The lower and upper tails each receive half of the unoccupied power.
        # For 99%, this retains the central interval from 0.5% to 99.5% of
        # cumulative, noise-subtracted signal power.
        cumulative_fraction = np.cumsum(signal_power) / total_signal_power
        tail_fraction = (1.0 - self.occupied_power_percent) / 2.0
        lower_index = int(np.searchsorted(cumulative_fraction, tail_fraction, side="left"))
        upper_index = int(
            np.searchsorted(cumulative_fraction, 1.0 - tail_fraction, side="left")
        )
        upper_index = min(upper_index, frequencies.size - 1)

        # Frequency bins represent finite-width intervals, not points. Include
        # half a bin at each edge so one occupied bin has one bin of bandwidth.
        bin_width_hz = float(np.median(np.diff(frequencies)))
        return float(frequencies[upper_index] - frequencies[lower_index] + bin_width_hz)

    @staticmethod
    def _channel_power_db(
        frequencies: np.ndarray,
        linear_power: np.ndarray,
        channel_region_hz: tuple[float, float] | None,
    ) -> float | None:
        if channel_region_hz is None:
            return None

        lower_hz, upper_hz = channel_region_hz
        if lower_hz > upper_hz:
            raise ValueError("channel_region_hz lower bound must not exceed its upper bound.")
        in_channel = (frequencies >= lower_hz) & (frequencies <= upper_hz)
        if not np.any(in_channel):
            return None

        # Values are per-bin powers, so integrating a channel means summing the
        # selected linear bin powers, followed by conversion back to dB.
        return float(10.0 * np.log10(np.sum(linear_power[in_channel])))

    @staticmethod
    def _validate_spectrum(
        frequency_offsets_hz: np.ndarray, power_spectrum_db: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        frequencies = np.asarray(frequency_offsets_hz, dtype=np.float64)
        power_db = np.asarray(power_spectrum_db, dtype=np.float64)
        if frequencies.ndim != 1 or power_db.ndim != 1:
            raise ValueError("frequency_offsets_hz and power_spectrum_db must be one-dimensional.")
        if frequencies.size < 2:
            raise ValueError("at least two frequency bins are required for measurements.")
        if frequencies.size != power_db.size:
            raise ValueError("frequency_offsets_hz and power_spectrum_db must have matching lengths.")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(power_db)):
            raise ValueError("frequency and power values must be finite.")
        if not np.all(np.diff(frequencies) > 0.0):
            raise ValueError("frequency_offsets_hz must be strictly increasing.")
        return frequencies, power_db
