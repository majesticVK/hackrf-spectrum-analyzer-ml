"""High-performance pyqtgraph spectrum plot; it contains no DSP processing."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt


class SpectrumView(pg.PlotWidget):
    """Display spectrum data supplied by processing-result snapshots."""

    def __init__(self) -> None:
        super().__init__(background="#0b1420")
        self.setLabel("bottom", "Frequency", units="MHz")
        self.getAxis("bottom").enableAutoSIPrefix(False)
        self._axis_bounds = None
        self.setLabel("left", "Relative power", units="dB")
        self.setTitle("Spectrum · normalized amplitude reference", color="#9fb4cc", size="10pt")
        self.showGrid(x=True, y=True, alpha=0.16)
        for axis_name in ("bottom", "left"):
            axis = self.getAxis(axis_name)
            axis.setPen(pg.mkPen("#2b3d54"))
            axis.setTextPen(pg.mkPen("#8ea4bd"))
        self.addLegend(offset=(10, 10))
        # A soft wide glow sits behind a bright thin trace, with a translucent
        # fill down to the floor, for a neon 'live instrument' look.
        self._glow_curve = self.plot(pen=pg.mkPen(color=(64, 224, 255, 70), width=6))
        self._curve = self.plot(pen=pg.mkPen("#63ecff", width=1.7), name="Live FFT")
        self._curve.setFillLevel(-200)
        self._curve.setFillBrush(pg.mkBrush(64, 224, 255, 38))
        self._hold_curve = self.plot(pen=pg.mkPen("#ffe14d", width=1.3), name="Peak hold")
        self._hold_curve.hide()
        self._marker_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#ff5ab8", width=1.4, style=Qt.PenStyle.DashLine)
        )
        self.addItem(self._marker_line)
        self._marker_line.hide()
        self.setYRange(-115, 0)
        self.enableAutoRange(axis="y", enable=False)
        # Glowing peak marker: a translucent halo behind a solid amber core.
        self._peak_halo = pg.ScatterPlotItem(size=22, brush=pg.mkBrush(255, 189, 69, 45), pen=None)
        self.addItem(self._peak_halo)
        self._peak_marker = pg.ScatterPlotItem(
            size=11,
            brush=pg.mkBrush("#ffca57"),
            pen=pg.mkPen("#fff4d6", width=1.4),
        )
        self.addItem(self._peak_marker)

    def update_spectrum(
        self,
        frequency_offsets_hz: np.ndarray,
        power_spectrum_db: np.ndarray,
        center_frequency_hz: float,
        peak_offset_hz: float,
        peak_power_db: float,
    ) -> None:
        """Render already-computed FFT power and its actual measurement marker."""

        frequency_mhz = (center_frequency_hz + frequency_offsets_hz) / 1_000_000.0
        self._glow_curve.setData(frequency_mhz, power_spectrum_db)
        self._curve.setData(frequency_mhz, power_spectrum_db)
        bounds = (float(frequency_mhz[0]), float(frequency_mhz[-1]))
        if bounds != self._axis_bounds:
            self.setXRange(*bounds, padding=0.01)
            self._axis_bounds = bounds
        peak_mhz = float((center_frequency_hz + peak_offset_hz) / 1_000_000.0)
        self._peak_marker.setData([peak_mhz], [peak_power_db])
        self._peak_halo.setData([peak_mhz], [peak_power_db])
        self._marker_line.setPos((center_frequency_hz + peak_offset_hz) / 1e6)
        self._marker_line.show()

    def update_peak_trace(self, offsets, power, center, enabled):
        self._hold_curve.setVisible(enabled)
        if enabled:
            self._hold_curve.setData((center + offsets) / 1e6, power)

    def clear_data(self) -> None:
        """Remove an old receiver model immediately during reconfiguration."""

        self._curve.clear()
        self._glow_curve.clear()
        self._hold_curve.clear()
        self._marker_line.hide()
        self._peak_marker.clear()
        self._peak_halo.clear()
        self._axis_bounds = None

    def set_peak_mode(self, enabled: bool) -> None:
        self._hold_curve.setVisible(enabled)
