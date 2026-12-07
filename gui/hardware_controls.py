"""Compact controls for receive-only HackRF live RX."""
from dataclasses import replace
from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                            QPushButton, QDoubleSpinBox, QSpinBox, QComboBox, QLabel,
                            QLineEdit)
from config.hardware_presets import HARDWARE_BANDS, hardware_preset
from config.band_taxonomy import resolve_band
from config.receiver_config import fft_size_for_rbw

class HardwareControls(QWidget):
    configuration_changed = pyqtSignal(object)
    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    recording_requested = pyqtSignal(bool, str)
    cleaning_requested = pyqtSignal()
    model_requested = pyqtSignal()

    def __init__(self, config):
        super().__init__()
        self._config = config
        self._syncing = False
        self._recording_active = False
        self._cleaning_active = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        bands = QHBoxLayout()
        self.band_buttons = {}
        for name in HARDWARE_BANDS:
            button = QPushButton(name)
            button.setObjectName("band")
            button.setCheckable(True)
            button.setMinimumHeight(42)
            button.clicked.connect(lambda _checked=False, n=name: self._set_preset(n))
            self.band_buttons[name] = button
            bands.addWidget(button, 1)
        root.addLayout(bands)

        self.frequency = self._number(1, 6000, " MHz", 6)
        self.span = self._number(8, 20, " MHz", 3)
        self.rbw = self._number(0.01, 2000, " kHz", 6)
        self.lna = QComboBox()
        self.vga = QComboBox()
        for value in range(0, 41, 8): self.lna.addItem(f"{value} dB", value)
        for value in range(0, 63, 2): self.vga.addItem(f"{value} dB", value)
        self.average = QSpinBox(); self.average.setRange(1, 32)
        self.dwell = QSpinBox(); self.dwell.setRange(0, 1000); self.dwell.setSuffix(" ms")
        self.history = QSpinBox(); self.history.setRange(20, 1000); self.history.setSuffix(" rows")
        self.channel_bw = self._number(1, 20000, " kHz", 3)
        self.window = QComboBox(); self.window.addItems(["hann", "hamming", "blackman", "rectangular"])
        self.amp = self._toggle("AMP")
        self.peak = self._toggle("PEAK")
        self.hold = self._toggle("HOLD")
        self.start = QPushButton("START RX"); self.start.setObjectName("primary")
        self.stop = QPushButton("STOP"); self.stop.setEnabled(False)
        self.reset = QPushButton("RESET")
        self.actual_rbw = QLabel()
        self.actual_rbw.setObjectName("hint")
        grid = QGridLayout()
        fields = [("FREQUENCY", self.frequency), ("SPAN / Fs", self.span),
                  ("TARGET Δf", self.rbw), ("LNA", self.lna), ("VGA", self.vga),
                  ("AVERAGE", self.average), ("FRAME INTERVAL", self.dwell)]
        for column, (title, widget) in enumerate(fields):
            grid.addWidget(QLabel(title), 0, column)
            grid.addWidget(widget, 1, column)
        for column, widget in enumerate([self.amp, self.peak, self.hold, self.reset, self.start, self.stop], len(fields)):
            grid.addWidget(widget, 0, column, 2, 1)
        root.addLayout(grid)
        extras = QHBoxLayout()
        for title, widget in [("WINDOW", self.window), ("WATERFALL", self.history), ("CHANNEL BW", self.channel_bw)]:
            extras.addWidget(QLabel(title)); extras.addWidget(widget)
        extras.addStretch(1); extras.addWidget(self.actual_rbw)
        root.addLayout(extras)

        dataset_actions = QHBoxLayout()
        self.dataset_label = QLineEdit("unlabeled")
        self.dataset_label.setPlaceholderText("class label")
        self.dataset_label.setMaximumWidth(180)
        self.record = QPushButton("● REC IQ")
        self.record.setObjectName("record")
        self.record.setCheckable(True)
        self.record.toggled.connect(self._record_toggled)
        self.clean = QPushButton("CLEAN DATA")
        self.clean.setObjectName("clean")
        self.clean.clicked.connect(self.cleaning_requested)
        self.model = QPushButton("LOAD MODEL")
        self.model.setObjectName("clean")
        self.model.setToolTip("Load a trained classifier folder (best.keras + labels.json) to label live signals.")
        self.model.clicked.connect(self.model_requested)
        self.dataset_band = QLabel()
        self.dataset_band.setObjectName("bandTarget")
        self.dataset_hint = QLabel("Raw IQ → validation → features → clustering → review queue")
        self.dataset_hint.setObjectName("hint")
        dataset_actions.addWidget(QLabel("DATA LABEL"))
        dataset_actions.addWidget(self.dataset_label)
        dataset_actions.addWidget(self.record)
        dataset_actions.addWidget(self.clean)
        dataset_actions.addWidget(self.model)
        dataset_actions.addWidget(self.dataset_band)
        dataset_actions.addWidget(self.dataset_hint)
        dataset_actions.addStretch(1)
        root.addLayout(dataset_actions)
        self.span.setToolTip("Sampled bandwidth. Live RX supports 8–20 MHz here.")
        self.rbw.setToolTip("FFT bin spacing target; actual Δf is Fs/N. Window ENBW is shown separately.")
        self.average.setToolTip("Average 1–32 recent FFT power traces. Higher values smooth noise but soften brief bursts.")
        self.amp.setToolTip("Enable the HackRF receive RF amplifier. Off by default.")
        self.hold.setToolTip("Freeze display; resuming discards queued old IQ and restarts timing.")
        self.dwell.setToolTip("0 selects the fastest preview (up to 60 updates/s). Larger intervals reduce refresh rate.")
        self.dataset_label.setToolTip("Ground-truth class stored in every JSON record, for example wifi or background_noise.")
        self.record.setToolTip("Record contiguous HackRF IQ windows until pressed again. Data is saved under dataset/.")
        self.clean.setToolTip("Audit the recorded dataset, extract RF features and create clustering and human-review files.")
        for widget in [self.frequency, self.span, self.rbw, self.average, self.dwell, self.history, self.channel_bw]:
            widget.setKeyboardTracking(False)
            widget.valueChanged.connect(self._emit_config)
        for widget in [self.lna, self.vga, self.window]: widget.currentIndexChanged.connect(self._emit_config)
        for widget in [self.amp, self.peak, self.hold]: widget.toggled.connect(self._emit_config)
        self.start.clicked.connect(self.start_requested)
        self.stop.clicked.connect(self.stop_requested)
        self.reset.clicked.connect(self.reset_requested)
        self._sync_widgets()

    @staticmethod
    def _number(low, high, suffix, decimals):
        widget = QDoubleSpinBox()
        widget.setDecimals(decimals); widget.setRange(low, high); widget.setSuffix(suffix)
        return widget

    @staticmethod
    def _toggle(label):
        widget = QPushButton(label)
        widget.setCheckable(True)
        return widget

    def _set_preset(self, name):
        self._config = hardware_preset(name, self._config)
        self._sync_widgets()
        self.configuration_changed.emit(self._config)

    def _record_toggled(self, active):
        if self._syncing:
            return
        label = self.dataset_label.text().strip() or "unlabeled"
        self.dataset_label.setText(label)
        self._recording_active = bool(active)
        self.dataset_label.setEnabled(not active)
        self.record.setText("● STARTING…" if active else "● REC IQ")
        self.recording_requested.emit(bool(active), label)

    def _emit_config(self, *_args):
        if self._syncing: return
        fs = self.span.value() * 1e6
        target = self.rbw.value() * 1e3
        center = self.frequency.value() * 1e6
        name = self._config.preset_name if center == self._config.center_frequency_hz else "Custom"
        self._config = replace(self._config, center_frequency_hz=center, sample_rate_hz=fs,
            fft_size=fft_size_for_rbw(fs, target), requested_rbw_hz=target,
            lna_gain_db=self.lna.currentData(),
            vga_gain_db=self.vga.currentData(),
            gain_db=float(self.lna.currentData() + self.vga.currentData()),
            amp_enabled=self.amp.isChecked(),
            average_frames=self.average.value(), dwell_ms=self.dwell.value(),
            waterfall_history=self.history.value(), channel_bandwidth_hz=min(fs, self.channel_bw.value()*1e3),
            window_type=self.window.currentText(), peak_trace_enabled=self.peak.isChecked(),
            hold=self.hold.isChecked(), preset_name=name)
        self._sync_widgets()
        self.configuration_changed.emit(self._config)

    def _sync_widgets(self):
        self._syncing = True
        try:
            c = self._config
            self.record.setEnabled(not self._cleaning_active)
            self.clean.setEnabled(not self._recording_active and not self._cleaning_active)
            self.dataset_label.setEnabled(not self._recording_active)
            for widget, value in [(self.frequency, c.center_frequency_hz/1e6), (self.span, c.sample_rate_hz/1e6),
                    (self.rbw, c.requested_rbw_hz/1e3), (self.average, c.average_frames), (self.dwell, c.dwell_ms),
                    (self.history, c.waterfall_history), (self.channel_bw, c.channel_bandwidth_hz/1e3)]: widget.setValue(value)
            self.lna.setCurrentIndex(self.lna.findData(c.lna_gain_db))
            self.vga.setCurrentIndex(self.vga.findData(c.vga_gain_db))
            self.window.setCurrentText(c.window_type)
            for widget, value in [(self.amp,c.amp_enabled), (self.peak,c.peak_trace_enabled), (self.hold,c.hold)]: widget.setChecked(value)
            for name, button in self.band_buttons.items(): button.setChecked(c.preset_name == name)
            self.actual_rbw.setText(f"FFT {c.fft_size} · Δf {c.frequency_resolution_hz:,.2f} Hz · Live preview")
            band = resolve_band(c.center_frequency_hz, c.preset_name)
            self.dataset_band.setText(
                f"BAND {band.name} · class {band.class_id}" if band is not None else "BAND Custom · unclassified"
            )
        finally:
            self._syncing = False

    def set_active_configuration(self, config):
        if config != self._config:
            self._config = config
            self._sync_widgets()

    def set_recording_state(self, active, captures=0, stored_bytes=0, message=None):
        """Reflect worker-owned recording state without re-emitting a request."""
        self._recording_active = bool(active)
        blocker = QSignalBlocker(self.record)
        self.record.setChecked(active)
        del blocker
        if active:
            size_mib = stored_bytes / 1024**2
            self.record.setText(f"■ STOP · {captures} · {size_mib:.0f} MiB")
        else:
            self.record.setText("● REC IQ" if message is None else message)
        self.dataset_label.setEnabled(not active)
        self.clean.setEnabled(not active and not self._cleaning_active)

    def set_cleaning_state(self, active, message=None):
        self._cleaning_active = bool(active)
        self.clean.setEnabled(not active and not self._recording_active)
        self.clean.setText("CLEANING…" if active else (message or "CLEAN DATA"))
        self.record.setEnabled(not active)

    def set_cleaning_progress(self, completed, total):
        self.clean.setText(f"CLEANING {completed}/{total}")

    @property
    def config(self): return self._config
