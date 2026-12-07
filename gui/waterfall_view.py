"""pyqtgraph waterfall renderer for the rolling NumPy history from WaterfallEngine."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF


class WaterfallView(pg.PlotWidget):
    """Render a time-frequency-power array provided by the processing worker."""

    def __init__(self) -> None:
        super().__init__(background="#0b1420")
        self.setLabel("bottom", "Frequency", units="MHz")
        self.getAxis("bottom").enableAutoSIPrefix(False)
        self.setLabel("left", "History", units="frames")
        self.invertY(True)
        self.setTitle("Waterfall · newest frame at bottom", color="#9fb4cc", size="10pt")
        for axis_name in ("bottom", "left"):
            axis = self.getAxis(axis_name)
            axis.setPen(pg.mkPen("#2b3d54"))
            axis.setTextPen(pg.mkPen("#8ea4bd"))
        self._image = pg.ImageItem(axisOrder="row-major")
        self.addItem(self._image)
        # 'Turbo'-style map: weak noise stays dark navy, strong signals burn to
        # hot red, giving a high-contrast, professional SDR waterfall.
        color_map = pg.ColorMap(
            [0.0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0],
            ["#050a1a", "#123a8f", "#1f8fd0", "#20d4c0", "#8ff64f", "#ffd23b", "#ff4d2e"],
        )
        self._image.setLookupTable(color_map.getLookupTable(0.0, 1.0, 256))

    def update_waterfall(
        self,
        waterfall_db: np.ndarray,
        frequency_offsets_hz: np.ndarray,
        center_frequency_hz: float,
    ) -> None:
        """Render the actual chronological rows returned by WaterfallEngine."""

        if waterfall_db.size == 0:
            return
        half_bin = (frequency_offsets_hz[1] - frequency_offsets_hz[0]) / 2
        low_mhz = (center_frequency_hz + frequency_offsets_hz[0] - half_bin) / 1_000_000.0
        high_mhz = (center_frequency_hz + frequency_offsets_hz[-1] + half_bin) / 1_000_000.0
        self._image.setImage(waterfall_db, autoLevels=False)
        self._image.setRect(QRectF(low_mhz, 0.0, high_mhz - low_mhz, waterfall_db.shape[0]))
        # A fixed relative-power scale avoids recoloring old rows as RF changes.
        self._image.setLevels((-110.0, -20.0))

    def clear_data(self) -> None:
        """Drop the displayed image when its underlying WaterfallEngine resets."""

        self._image.clear()
