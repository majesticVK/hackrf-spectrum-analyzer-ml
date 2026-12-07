"""Single source of truth for the receive-only HackRF receiver model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReceiverConfig:
    """Complete configuration for one receive-only HackRF acquisition.

    ``sample_rate_hz`` sets both observable complex-IQ bandwidth (``Fs``) and
    the frequency axis extent of ``[-Fs/2, Fs/2)`` around the RF center.
    ``fft_size`` sets resolution exactly to ``Fs / N``. ``requested_rbw_hz`` is
    the user's requested display value; ``frequency_resolution_hz`` is the
    actual FFT-bin resolution shown by the application.
    """

    center_frequency_hz: float = 915_000_000.0
    sample_rate_hz: float = 256_000.0
    fft_size: int = 4_096
    gain_db: float = 0.0
    window_type: str = "hann"
    requested_rbw_hz: float = 62.5
    average_frames: int = 2
    peak_trace_enabled: bool = False
    hold: bool = False
    dwell_ms: int = 25
    waterfall_history: int = 160
    channel_bandwidth_hz: float = 20_000.0
    preset_name: str = "915 MHz"
    lna_gain_db: int | None = None
    vga_gain_db: int | None = None
    amp_enabled: bool = False

    def __post_init__(self) -> None:
        if (self.lna_gain_db is None) != (self.vga_gain_db is None):
            raise ValueError("LNA and VGA gains must be supplied together.")
        if self.lna_gain_db is not None:
            if self.lna_gain_db not in range(0, 41, 8) or self.vga_gain_db not in range(0, 63, 2):
                raise ValueError("LNA must be 0–40 dB in steps of 8; VGA 0–62 dB in steps of 2.")
        for name in ("center_frequency_hz", "sample_rate_hz", "gain_db", "requested_rbw_hz", "channel_bandwidth_hz"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
        for name in ("average_frames", "waterfall_history", "dwell_ms"):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer.")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be greater than zero.")
        if not isinstance(self.fft_size, int) or self.fft_size <= 0:
            raise ValueError("fft_size must be a positive integer.")
        if self.window_type not in {"rectangular", "hann", "hamming", "blackman"}:
            raise ValueError("window_type must be rectangular, hann, hamming, or blackman.")
        if self.requested_rbw_hz <= 0.0:
            raise ValueError("requested_rbw_hz must be greater than zero.")
        if self.average_frames <= 0 or self.waterfall_history <= 0:
            raise ValueError("average_frames and waterfall_history must be positive.")
        if self.dwell_ms < 0 or self.channel_bandwidth_hz <= 0.0:
            raise ValueError("dwell_ms cannot be negative and channel_bandwidth_hz must be positive.")

    @property
    def frequency_resolution_hz(self) -> float:
        """Actual FFT-bin resolution, Δf = Fs / N."""

        return self.sample_rate_hz / self.fft_size

    @property
    def observable_bandwidth_hz(self) -> float:
        """Total complex-IQ observable bandwidth, equal to the sample rate."""

        return self.sample_rate_hz

    @property
    def span_hz(self) -> float:
        """GUI synonym for the observable bandwidth, never independent."""

        return self.observable_bandwidth_hz

    @property
    def rbw_hz(self) -> float:
        """Compatibility alias for the requested RBW control value."""

        return self.requested_rbw_hz

    @property
    def lower_observable_frequency_hz(self) -> float:
        return self.center_frequency_hz - self.sample_rate_hz / 2.0

    @property
    def upper_observable_frequency_hz(self) -> float:
        return self.center_frequency_hz + self.sample_rate_hz / 2.0


def fft_size_for_rbw(sample_rate_hz: float, requested_rbw_hz: float) -> int:
    """Select a practical power-of-two FFT size nearest to a requested RBW."""

    if not np.isfinite(sample_rate_hz) or not np.isfinite(requested_rbw_hz) or sample_rate_hz <= 0.0 or requested_rbw_hz <= 0.0:
        raise ValueError("sample_rate_hz and requested_rbw_hz must be greater than zero.")
    target_size = sample_rate_hz / requested_rbw_hz
    exponent = int(np.clip(round(np.log2(target_size)), 8, 14))
    return 2**exponent
