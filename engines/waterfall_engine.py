"""Rolling waterfall storage with no GUI or rendering dependencies.

A waterfall (also called a spectrogram) is a three-dimensional view of spectrum
data: each row is one point in time, each column is one frequency bin, and the
cell value is that bin's power (normally dB). This engine stores the
frequency-by-time plane as a two-dimensional array; a GUI can later choose
colours to render its power values.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class WaterfallEngine:
    """Keep the most recent power-spectrum frames in chronological row order."""

    def __init__(self, history_length: int) -> None:
        if not isinstance(history_length, int) or history_length <= 0:
            raise ValueError("history_length must be a positive integer.")
        self.history_length = history_length
        self._frames: deque[np.ndarray] = deque(maxlen=history_length)
        self._frame_width: int | None = None

    def add_frame(self, power_spectrum: np.ndarray) -> None:
        """Append one real-valued FFT power frame as the newest waterfall row.

        All frames must use the same FFT size. Once ``history_length`` rows are
        present, deque automatically removes the oldest row before retaining
        the new one.
        """

        frame = np.asarray(power_spectrum)
        if frame.ndim != 1:
            raise ValueError("power_spectrum must be a one-dimensional array.")
        if frame.size == 0:
            raise ValueError("power_spectrum must not be empty.")
        if np.iscomplexobj(frame) or not np.issubdtype(frame.dtype, np.number):
            raise ValueError("power_spectrum must contain real numeric power values.")
        if not np.all(np.isfinite(frame)):
            raise ValueError("power_spectrum must not contain NaN or infinite values.")
        if self._frame_width is not None and frame.size != self._frame_width:
            raise ValueError(
                f"power_spectrum must contain {self._frame_width} bins, not {frame.size}."
            )

        self._frame_width = frame.size
        # Copy input data so future caller changes do not alter stored history.
        self._frames.append(frame.astype(np.float64, copy=True))

    def get_waterfall(self) -> np.ndarray:
        """Return rows from oldest to newest, with the newest row at the bottom."""

        width = self._frame_width or 0
        if not self._frames:
            return np.empty((0, width), dtype=np.float64)
        return np.stack(self._frames)

    def clear(self) -> None:
        """Remove all captured frames while retaining the established FFT width."""

        self._frames.clear()
