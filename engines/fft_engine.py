"""FFT-based, GUI-independent spectrum calculations.

An FFT expresses a block of time-domain IQ samples as equally spaced frequency
bins. For a sample rate ``Fs`` and FFT size ``N``, adjacent bins are ``Fs / N``
Hz apart; this is the frequency resolution. A longer FFT improves resolution
but also requires a longer time capture.

Real captures rarely contain an exact integer number of waveform cycles. The
abrupt ends of a capture then spread energy into neighbouring bins, an effect
called spectral leakage. A window tapers the block edges to reduce that spread,
at the cost of broadening a signal's main lobe. The selected window is applied
before the FFT.

``numpy.fft.fft`` places DC first and negative frequencies at the end. IQ data
has useful positive and negative frequency offsets around DC, so ``fftshift``
reorders the result and axis from negative offsets through zero to positive
offsets. This is a representation change only; it does not alter the spectrum.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class FFTSpectrumEngine:
    """Convert one complex IQ frame at a time into a shifted dB power spectrum."""

    _WINDOWS = {
        "rectangular": np.ones,
        "hann": np.hanning,
        "hamming": np.hamming,
        "blackman": np.blackman,
    }

    def __init__(
        self,
        fft_size: int,
        sample_rate_hz: float,
        window: str = "hann",
        average_frames: int = 1,
    ) -> None:
        if not isinstance(fft_size, int) or fft_size <= 0:
            raise ValueError("fft_size must be a positive integer.")
        if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be greater than zero.")
        if window not in self._WINDOWS:
            choices = ", ".join(self._WINDOWS)
            raise ValueError(f"Unsupported window '{window}'. Choose one of: {choices}.")
        if not isinstance(average_frames, int) or average_frames <= 0:
            raise ValueError("average_frames must be a positive integer.")

        self.fft_size = fft_size
        self.sample_rate_hz = float(sample_rate_hz)
        self.window_name = window
        self.average_frames = average_frames
        self._window = self._WINDOWS[window](fft_size).astype(np.float64)
        self._window_sum = float(np.sum(self._window))
        if self._window_sum <= 0:
            raise ValueError("fft_size is too small for the selected window.")
        self._power_history: deque[np.ndarray] = deque()
        self._power_sum = np.zeros(fft_size, dtype=np.float64)
        self._frequency_offsets_hz = np.fft.fftshift(
            np.fft.fftfreq(fft_size, d=1.0 / self.sample_rate_hz)
        )

    @property
    def enbw_bins(self) -> float:
        """Equivalent noise bandwidth in bins for coherent-gain normalization."""
        return float(self.fft_size * np.sum(self._window ** 2) / self._window_sum ** 2)

    @property
    def frequency_resolution_hz(self) -> float:
        """The spacing between consecutive FFT frequency bins, in Hz."""

        return self.sample_rate_hz / self.fft_size

    def process(self, iq_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return shifted frequency offsets and averaged normalized power in dB.

        ``iq_samples`` must be a finite, one-dimensional complex array with
        exactly ``fft_size`` samples. The power is normalized by the window's
        coherent gain, so a bin-centred complex tone of amplitude 1.0 reads
        approximately 0 dB relative to the normalized reference.
        """

        samples = self._validate_iq_samples(iq_samples)

        # FFT is complex because IQ has independent I and Q components. Squared
        # magnitude converts each complex bin to linear power. Normalizing by
        # sum(window)**2 preserves a bin-centred tone's amplitude reference.
        fft_result = np.fft.fft(samples * self._window)
        shifted_fft = np.fft.fftshift(fft_result)
        linear_power = (np.abs(shifted_fft) ** 2) / (self._window_sum**2)

        # Average in linear power, never in dB. dB is logarithmic, so averaging
        # dB values would produce a physically misleading noise level.
        if len(self._power_history) == self.average_frames:
            self._power_sum -= self._power_history.popleft()
        self._power_history.append(linear_power)
        self._power_sum += linear_power
        averaged_power = self._power_sum / len(self._power_history)
        reference_floor = np.finfo(np.float64).tiny
        power_db = 10.0 * np.log10(np.maximum(averaged_power, reference_floor))

        return self._frequency_offsets_hz.copy(), power_db

    def reset_averaging(self) -> None:
        """Discard previous frames from the running power average."""

        self._power_history.clear()
        self._power_sum.fill(0.0)

    def _validate_iq_samples(self, iq_samples: np.ndarray) -> np.ndarray:
        """Validate a single FFT frame and convert it to stable compute precision."""

        samples = np.asarray(iq_samples)
        if samples.ndim != 1:
            raise ValueError("iq_samples must be a one-dimensional array.")
        if samples.size != self.fft_size:
            raise ValueError(f"iq_samples must contain exactly {self.fft_size} samples.")
        if not np.iscomplexobj(samples):
            raise ValueError("iq_samples must contain complex IQ values.")
        if not np.all(np.isfinite(samples)):
            raise ValueError("iq_samples must not contain NaN or infinite values.")
        return samples.astype(np.complex128, copy=False)
