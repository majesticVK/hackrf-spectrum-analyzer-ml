"""Main PyQt6 window for the receive-only HackRF spectrum analyzer."""

from __future__ import annotations
import json
from pathlib import Path
import re
import sys
import time

from PyQt6.QtCore import QProcess, QTimer
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QHeaderView,
    QTextBrowser,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from config.hardware_presets import hardware_preset as default_receiver_config
from engines.classifier import ClassifierUnavailable, SignalClassifier
from engines.feature_classifier import (
    ClassifierUnavailable as FeatureClassifierUnavailable,
    FeatureSignalClassifier,
)
from .detection_banner import DetectionBanner
from .hardware_controls import HardwareControls as ControlPanel
from .processing_worker import ProcessingConfig, ProcessingResult
from .hardware_worker import HardwareWorker as ProcessingWorker
from .spectrum_view import SpectrumView
from .waterfall_view import WaterfallView


def _value_label() -> QLabel:
    label = QLabel("—")
    label.setObjectName("readout")
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class MainWindow(QMainWindow):
    """Compose the GUI and present real worker results without DSP in Qt slots."""

    def __init__(self, auto_start: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("ISM Spectrum Analyzer — HackRF RX")
        self.resize(1600, 940)
        self.setMinimumSize(1180, 760)
        self._worker: ProcessingWorker | None = None
        self._expected_revision = 0
        self._closing = False
        self._last_error = ""
        self._displayed_configuration = None
        self._last_render_at = None
        self._display_fps = 0.0
        self._last_table_at = 0.0
        self._recording_status = None
        self._cleaning_process: QProcess | None = None
        self._cleaning_output = ""
        self._classifier = None
        self._model_loaded = False
        self._build_ui()
        self._clear_receiver_state()
        self._on_status("STOPPED")
        self._display_timer = QTimer(self)
        self._display_timer.timeout.connect(self._poll_result)
        self._display_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._display_timer.start(16)
        if auto_start:
            QTimer.singleShot(0, self._start_worker)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)
        root_layout.addWidget(self._build_header())
        self.error_banner = QLabel()
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        root_layout.addWidget(self.error_banner)

        self.controls = ControlPanel(default_receiver_config())
        self.controls.configuration_changed.connect(self._update_configuration)
        self.controls.start_requested.connect(self._start_worker)
        self.controls.stop_requested.connect(self._stop_worker)
        self.controls.reset_requested.connect(self._reset_worker)
        self.controls.recording_requested.connect(self._set_recording)
        self.controls.cleaning_requested.connect(self._start_cleaning)
        self.controls.model_requested.connect(self._load_model)
        root_layout.addWidget(self.controls)

        self.spectrum = SpectrumView()
        self.waterfall = WaterfallView()
        self.waterfall.setXLink(self.spectrum)
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.addWidget(self.spectrum)
        plots.addWidget(self.waterfall)
        plots.setSizes([470, 300])

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        scroll.setWidget(self._build_information_tabs())

        # Pin the detection HUD at the top of the right column so it stays
        # visible while the analysis tables below it scroll.
        self.detection_banner = DetectionBanner()
        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.detection_banner)
        right_layout.addWidget(scroll, 1)

        main_splitter.addWidget(plots)
        main_splitter.addWidget(right_column)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setSizes([1100, 440])
        root_layout.addWidget(main_splitter, 1)
        self.setCentralWidget(root)
        self._build_status_bar()

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        title = QLabel("ISM SPECTRUM ANALYZER")
        title.setObjectName("title")
        self.application_status = QLabel("STARTING")
        self.application_status.setObjectName("state")
        self.header_fps = QLabel("FPS: —")
        self.header_latency = QLabel("Process: —")
        self.source_status = QLabel("HackRF · receive only")
        layout.addWidget(title)
        layout.addWidget(self.source_status)
        layout.addStretch(1)
        layout.addWidget(self.application_status)
        layout.addWidget(self.header_fps)
        layout.addWidget(self.header_latency)
        return header

    def _build_information_tabs(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        for title, section in [("MEASUREMENTS", self._build_measurement_panel()),
                               ("SIGNAL CANDIDATES", self._build_detection_panel()),
                               ("RF FEATURE ANALYSIS", self._build_analysis_panel())]:
            heading = QLabel(title); heading.setObjectName("sectionTitle")
            layout.addWidget(heading); layout.addWidget(section)
        self.detection_table.setFixedHeight(145)
        self.analysis_table.setFixedHeight(170)
        notes = QLabel("Live preview uses the newest IQ and skips intervening samples. Tracks reset across gaps.\nPower is relative, not calibrated dBm.")
        notes.setWordWrap(True); notes.setObjectName("hint"); layout.addWidget(notes)
        return panel


    def _build_measurement_panel(self) -> QWidget:
        panel = QWidget()
        form = QFormLayout(panel)
        self.measurements = {name: _value_label() for name in [
            "Predicted signal",
            "Marker frequency",
            "Peak frequency",
            "Peak power",
            "Noise floor",
            "SNR",
            "Occupied bandwidth",
            "Channel power",
        ]}
        labels = {"SNR": "Peak / floor", "Occupied bandwidth": "Whole-span 99% BW", "Channel power": "Channel power (relative)", "Predicted signal": "Predicted signal (model)"}
        for index, (name, label) in enumerate(self.measurements.items()):
            label.setWordWrap(True)
            form.addRow(labels.get(name, name), label)
        return panel

    def _build_detection_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.detection_count = QLabel("Candidates: 0")
        self.detection_table = QTableWidget(0, 4)
        self.detection_table.setHorizontalHeaderLabels(["RF center (MHz)", "Bandwidth", "Relative peak", "Status"])
        self.detection_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.detection_table.horizontalHeader().setStretchLastSection(True)
        self.detection_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.detection_count)
        layout.addWidget(self.detection_table)
        return panel

    def _build_analysis_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.analysis_table = QTableWidget(0, 12)
        self.analysis_table.setHorizontalHeaderLabels(
            [
                "ID",
                "Center",
                "BW",
                "Peak",
                "Duration",
                "Burst dur.",
                "Burst int.",
                "Stability",
                "Net move",
                "Mean step",
                "Occupied BW",
                "Occupancy",
            ]
        )
        self.analysis_table.horizontalHeader().setStretchLastSection(True)
        self.analysis_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.analysis_table.horizontalHeaderItem(1).setText("RF center (MHz)")
        self.analysis_table.setAlternatingRowColors(True)
        self.detection_table.setAlternatingRowColors(True)
        self.analysis_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.analysis_table)
        return panel

    def _build_status_bar(self) -> None:
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.status_values = {name: QLabel(value) for name, value in [
            ("run", "STOPPED"),
            ("fps", "FPS: —"),
            ("block", "Block: —"),
            ("sample_rate", "Sample rate: —"),
            ("fft", "FFT: —"),
            ("center", "Center: —"),
            ("span", "Span: —"),
        ]}
        for label in self.status_values.values():
            status_bar.addPermanentWidget(label)

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = ProcessingWorker(self.controls.config)
        self._expected_revision = 0
        self._last_error = ""
        self.error_banner.hide()
        self._clear_receiver_state()
        self._worker.status_changed.connect(self._on_status)
        self._worker.processing_error.connect(self._on_error)
        self._worker.recording_status.connect(self._on_recording_status)
        self._worker.recording_error.connect(self._on_recording_error)
        self._worker.finished.connect(self._worker_finished)
        if hasattr(self._worker, "classifier_error"):
            self._worker.classifier_error.connect(self._on_classifier_error)
        if self._classifier is not None and hasattr(self._worker, "set_classifier"):
            self._worker.set_classifier(self._classifier)
        self.controls.start.setEnabled(False)
        self.controls.stop.setEnabled(True)
        self._worker.start()

    def _poll_result(self) -> None:
        if self._worker is not None:
            result = self._worker.take_latest_result()
            if result is not None:
                self._on_result(result)

    def _worker_finished(self) -> None:
        self.controls.start.setEnabled(True)
        self.controls.stop.setEnabled(False)
        self.controls.set_recording_state(False)
        self._recording_status = None
        if self._closing:
            self.close()

    def _stop_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.application_status.setText("STOPPING")
            if hasattr(self._worker, "request_recording"):
                self._worker.request_recording(False, self.controls.dataset_label.text())
            self._worker.stop()

    def _set_recording(self, active: bool, label: str) -> None:
        if active and (self._worker is None or not self._worker.isRunning()):
            self._start_worker()
        if self._worker is None:
            self.controls.set_recording_state(False)
            return
        try:
            self._worker.request_recording(active, label)
        except (ValueError, OSError) as error:
            self.controls.set_recording_state(False)
            self._on_recording_error(str(error))

    def _on_recording_status(self, status) -> None:
        self._recording_status = status
        self.controls.record.setToolTip(f"Dataset session: {status.session_directory}")
        self.controls.set_recording_state(
            status.active,
            status.completed_capture_count,
            status.stored_bytes,
        )
        if status.active:
            self.error_banner.hide()
            self.source_status.setText(
                f"HackRF RX · RECORDING {status.label} · "
                f"{status.completed_capture_count} captures · {status.stored_bytes / 1024**2:.0f} MiB"
            )

    def _on_recording_error(self, message: str) -> None:
        self._recording_status = None
        self.controls.set_recording_state(False)
        self.error_banner.setText(message + "  Existing completed captures are safe in dataset/captures/.")
        self.error_banner.show()

    def _load_model(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Select a trained model folder (feature_model.json, or best.keras + labels.json)"
        )
        if not directory:
            return
        directory_path = Path(directory)
        has_feature = (directory_path / "feature_model.json").is_file()
        has_keras = any(directory_path.glob("*.keras"))
        if not has_feature and not has_keras:
            # Common mistake: selecting the parent (e.g. "models") instead of the
            # trained model folder that actually holds feature_model.json.
            try:
                nested = [p.name for p in directory_path.iterdir()
                          if p.is_dir() and (p / "feature_model.json").is_file()]
            except OSError:
                nested = []
            hint = (f"  Did you mean the subfolder “{nested[0]}”?" if nested
                    else "  Pick the folder that contains feature_model.json (e.g. models/feature_rf).")
            self._classifier = None
            self._model_loaded = False
            self.measurements["Predicted signal"].setText("No model loaded")
            self.detection_banner.show_idle("NO MODEL", "select the model folder (e.g. models/feature_rf)")
            self.error_banner.setText(f"No model found in “{directory_path.name}”." + hint)
            self.error_banner.show()
            return
        try:
            # A random-forest feature model (numpy, no TensorFlow) is preferred
            # when present; otherwise fall back to a Keras spectrogram model.
            if has_feature:
                classifier = FeatureSignalClassifier(directory)
            else:
                classifier = SignalClassifier(directory)
        except (ClassifierUnavailable, FeatureClassifierUnavailable) as error:
            self._classifier = None
            self._model_loaded = False
            self.measurements["Predicted signal"].setText("No model loaded")
            self.detection_banner.show_idle("NO MODEL", "load a model to begin")
            self.error_banner.setText(f"Could not load model: {error}")
            self.error_banner.show()
            return
        except Exception as error:  # pragma: no cover - defensive
            self._classifier = None
            self._model_loaded = False
            self.error_banner.setText(f"Could not load model: {error}")
            self.error_banner.show()
            return
        self._classifier = classifier
        self._model_loaded = True
        self.error_banner.hide()
        self.measurements["Predicted signal"].setText("analyzing…")
        self.detection_banner.show_idle("ANALYZING…", "model loaded — waiting for signal")
        self.controls.model.setToolTip("Model loaded: " + ", ".join(classifier.labels))
        if self._worker is not None and hasattr(self._worker, "set_classifier"):
            self._worker.set_classifier(classifier)

    def _on_classifier_error(self, message: str) -> None:
        self._classifier = None
        self._model_loaded = False
        self.measurements["Predicted signal"].setText("No model loaded")
        self.detection_banner.show_idle("CLASSIFIER OFFLINE", "load a model to resume detection")
        self.error_banner.setText(message)
        self.error_banner.show()

    def _start_cleaning(self) -> None:
        if self._cleaning_process is not None and self._cleaning_process.state() != QProcess.ProcessState.NotRunning:
            return
        if self._recording_status is not None and self._recording_status.active:
            self._on_recording_error("Stop IQ recording before cleaning the dataset.")
            return
        project_root = Path(__file__).resolve().parents[1]
        dataset_root = project_root / "dataset"
        if not (dataset_root / "manifest.jsonl").is_file():
            self._on_recording_error("No recorded dataset manifest exists yet.")
            return
        self._cleaning_output = ""
        self.error_banner.hide()
        process = QProcess(self)
        self._cleaning_process = process
        process.setWorkingDirectory(str(project_root))
        process.setProgram(sys.executable)
        process.setArguments([
            str(project_root / "tools" / "clean_iq_dataset.py"),
            "--dataset", str(dataset_root),
            "--rebuild-manifest",
        ])
        process.readyReadStandardOutput.connect(self._read_cleaning_output)
        process.readyReadStandardError.connect(self._read_cleaning_error)
        process.finished.connect(self._cleaning_finished)
        process.errorOccurred.connect(self._cleaning_process_error)
        self.controls.set_cleaning_state(True)
        self.controls.clean.setToolTip("Auditing dataset files. Raw IQ remains unchanged.")
        process.start()

    def _read_cleaning_output(self) -> None:
        if self._cleaning_process is None:
            return
        chunk = bytes(self._cleaning_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._cleaning_output += chunk
        matches = re.findall(r"Audited (\d+)/(\d+) captures", self._cleaning_output)
        if matches:
            completed, total = matches[-1]
            self.controls.set_cleaning_progress(int(completed), int(total))

    def _read_cleaning_error(self) -> None:
        if self._cleaning_process is not None:
            self._cleaning_output += bytes(self._cleaning_process.readAllStandardError()).decode(
                "utf-8", errors="replace"
            )

    def _cleaning_process_error(self, _error) -> None:
        if self._cleaning_process is not None and self._cleaning_process.state() == QProcess.ProcessState.NotRunning:
            self.controls.set_cleaning_state(False)
            self.error_banner.setText("Dataset cleaner could not start: " + self._cleaning_process.errorString())
            self.error_banner.show()

    def _cleaning_finished(self, exit_code: int, _exit_status) -> None:
        self._read_cleaning_output()
        self._read_cleaning_error()
        if exit_code != 0:
            message = self._cleaning_output.strip().splitlines()[-1] if self._cleaning_output.strip() else "Unknown error"
            self.controls.set_cleaning_state(False)
            self.error_banner.setText("Dataset cleaning failed: " + message)
            self.error_banner.show()
            return
        try:
            start = self._cleaning_output.rfind("\n{")
            summary = json.loads(self._cleaning_output[start + 1 if start >= 0 else 0 :])
            accepted = int(summary["accepted_capture_count"])
            total = int(summary["input_capture_count"])
            output = str(summary["output_directory"])
            self.controls.set_cleaning_state(False, f"CLEANED {accepted}/{total}")
            self.controls.clean.setToolTip(f"Latest cleaning output: {output}")
            self.dataset_cleaning_summary = summary
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self.controls.set_cleaning_state(False)
            self.error_banner.setText(f"Dataset cleaned, but its summary could not be read: {error}")
            self.error_banner.show()

    def _reset_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._expected_revision = self._worker.request_reset()
        self._clear_receiver_state()

    def _update_configuration(self, config: ProcessingConfig) -> None:
        # A source/FFT configuration transition invalidates every old display:
        # no previous-band detection, peak, or waterfall row remains visible.
        # Hold and peak mode are display actions; retain the frozen display.
        previous = self._displayed_configuration
        receiver_changed = previous is None or any(
            getattr(previous, name) != getattr(config, name)
            for name in ("center_frequency_hz", "sample_rate_hz", "fft_size")
        )
        if not config.hold or receiver_changed:
            self._clear_receiver_state()
        if self._worker is not None and self._worker.isRunning():
            self._expected_revision = self._worker.update_config(config)

    def _on_status(self, status: str) -> None:
        if self._last_error and status == "STOPPED":
            status = "ERROR"
        self.application_status.setText(status)
        self.status_values["run"].setText(status)

    def _on_error(self, message: str) -> None:
        self._last_error = message
        self._on_status("ERROR")
        self.error_banner.setText(message + "  Check the HackRF and its USB connection, then retry.")
        self.error_banner.show()

    def _on_result(self, result: ProcessingResult) -> None:
        if result.revision != self._expected_revision:
            return
        self.controls.set_active_configuration(result.configuration)
        self._displayed_configuration = result.configuration
        if self._recording_status is not None and self._recording_status.active:
            status = self._recording_status
            self.source_status.setText(
                f"HackRF RX · RECORDING {status.label} · "
                f"{status.completed_capture_count} captures · {status.stored_bytes / 1024**2:.0f} MiB"
            )
        else:
            self.source_status.setText(
                f"HackRF RX · latest IQ · skipped {result.skipped_samples / 1e6:.1f} M samples"
            )
        self.setWindowTitle("ISM Spectrum Analyzer — HackRF RX")
        if getattr(self, "_peak_mode", None) != result.configuration.peak_trace_enabled:
            self._peak_mode = result.configuration.peak_trace_enabled
            self.spectrum.set_peak_mode(self._peak_mode)
        measurement = result.measurements
        self.spectrum.update_spectrum(
            result.frequency_offsets_hz,
            result.power_spectrum_db,
            result.center_frequency_hz,
            measurement.peak_frequency_hz,
            measurement.peak_power_db,
        )
        self.spectrum.update_peak_trace(result.frequency_offsets_hz, result.display_power_spectrum_db,
                                        result.center_frequency_hz, result.configuration.peak_trace_enabled)
        self.waterfall.update_waterfall(
            result.waterfall_db, result.frequency_offsets_hz, result.center_frequency_hz
        )
        absolute_peak_hz = result.center_frequency_hz + measurement.peak_frequency_hz
        self.measurements["Marker frequency"].setText(f"{absolute_peak_hz / 1e6:.6f} MHz")
        self.measurements["Peak frequency"].setText(
            f"{absolute_peak_hz / 1e6:.6f} MHz ({measurement.peak_frequency_hz:+,.1f} Hz)"
        )
        self.measurements["Peak power"].setText(f"{measurement.peak_power_db:.2f} dB")
        self.measurements["Noise floor"].setText(f"{measurement.noise_floor_db:.2f} dB")
        self.measurements["SNR"].setText(
            "Not detected" if measurement.snr_db is None else f"{measurement.snr_db:.2f} dB"
        )
        self.measurements["Occupied bandwidth"].setText(
            "Not detected"
            if measurement.occupied_bandwidth_hz is None
            else f"{measurement.occupied_bandwidth_hz:,.1f} Hz"
        )
        self.measurements["Channel power"].setText(
            "Not selected"
            if measurement.channel_power_db is None
            else f"{measurement.channel_power_db:.2f} dB"
        )
        prediction = getattr(result, "prediction", None)
        if prediction is not None:
            group = getattr(prediction, "group_label", "")
            if group and group != prediction.label:
                # Grouped category (e.g. "2.4 GHz hopper") is reported first
                # because it is far more reliable than the within-group split;
                # the best single guess follows in parentheses.
                confidence = getattr(prediction, "group_confidence", prediction.confidence)
                detail = getattr(prediction, "group_detail", "")
                text = f"{group} · {confidence:.0%}" + (f"  ({detail})" if detail else "")
            else:
                text = f"{prediction.label} · {prediction.confidence:.0%}"
            self.measurements["Predicted signal"].setText(text)
            self.detection_banner.show_prediction(prediction, getattr(self._classifier, "groups", {}))
        elif not self._model_loaded:
            self.measurements["Predicted signal"].setText("No model loaded")
        now = time.monotonic()
        if now - self._last_table_at >= .2:
            self._update_detection_table(result)
            self._update_analysis_table(result)
            self._last_table_at = now

        if self._last_render_at is not None:
            instant = 1 / max(now - self._last_render_at, 1e-6)
            self._display_fps = instant if self._display_fps == 0 else .85*self._display_fps + .15*instant
        self._last_render_at = now
        self.header_fps.setText(f"Display: {self._display_fps:.0f} FPS")
        age = (now - result.received_at_monotonic)*1000 if result.received_at_monotonic is not None else None
        self.header_latency.setText(f"Host age: {age:.0f} ms" if age is not None else "Host age: —")
        self.header_latency.setToolTip("Elapsed since USB callback delivery, including processing and UI waiting. Excludes device/USB transfer time.")
        self.status_values["fps"].setText(f"DSP: {result.processing_fps:.1f} FPS")
        self.status_values["block"].setText(f"Block: {result.processing_time_ms:.2f} ms")
        self.status_values["sample_rate"].setText(f"Sample rate: {result.sample_rate_hz / 1e6:.3f} MS/s")
        self.status_values["fft"].setText(
            f"FFT: {result.fft_size} / Δf {result.configuration.frequency_resolution_hz:.2f} Hz"
        )
        self.status_values["center"].setText(f"Center: {result.center_frequency_hz / 1e6:.3f} MHz")
        self.status_values["span"].setText(f"Span: {result.sample_rate_hz / 1e6:.3f} MHz")

    def _clear_receiver_state(self) -> None:
        """Clear stale prior-band visual and tabular state before a worker rebuild."""

        self.spectrum.clear_data()
        self.waterfall.clear_data()
        config = self.controls.config
        self._last_render_at = None
        self._display_fps = 0.0
        self._last_table_at = 0.0
        self.spectrum.setXRange((config.center_frequency_hz-config.sample_rate_hz/2)/1e6,
                                (config.center_frequency_hz+config.sample_rate_hz/2)/1e6, padding=0)
        self.waterfall.setYRange(0, config.waterfall_history, padding=0)
        self.detection_count.setText("Candidates: 0")
        self.detection_table.setRowCount(0)
        self.analysis_table.setRowCount(0)
        for value in self.measurements.values():
            value.setText("—")

    def _update_detection_table(self, result: ProcessingResult) -> None:
        self.detection_count.setText(f"Candidates: {len(result.detections)}")
        self.detection_table.setRowCount(len(result.detections))
        for row, signal in enumerate(result.detections):
            values = [
                f"{(result.center_frequency_hz + signal.center_frequency_hz) / 1e6:.6f}",
                f"{signal.bandwidth_hz:,.1f} Hz",
                f"{signal.peak_power_db:.1f} dB",
                "ACTIVE",
            ]
            for column, value in enumerate(values):
                self.detection_table.setItem(row, column, QTableWidgetItem(value))

    def _update_analysis_table(self, result: ProcessingResult) -> None:
        self.analysis_table.setRowCount(len(result.features))
        for row, feature in enumerate(result.features):
            burst = "—" if feature.burst_duration_s is None else f"{feature.burst_duration_s:.3f} s"
            interval = "—" if feature.burst_interval_s is None else f"{feature.burst_interval_s:.3f} s"
            values = [
                str(feature.track_id),
                f"{(result.center_frequency_hz + feature.center_frequency_hz) / 1e6:.6f}",
                f"{feature.bandwidth_hz:,.1f} Hz",
                f"{feature.peak_power_db:.1f} dB",
                f"{feature.duration_s:.3f} s",
                burst,
                interval,
                f"{feature.frequency_stability_hz:.1f} Hz",
                f"{feature.frequency_movement_net_hz:+,.1f} Hz",
                f"{feature.frequency_movement_mean_step_hz:.1f} Hz",
                f"{feature.occupied_bandwidth_hz:.1f} Hz",
                f"{feature.spectral_occupancy_percent:.3f}%",
            ]
            for column, value in enumerate(values):
                self.analysis_table.setItem(row, column, QTableWidgetItem(value))

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._cleaning_process is not None and self._cleaning_process.state() != QProcess.ProcessState.NotRunning:
            self._cleaning_process.terminate()
        if self._worker is not None and self._worker.isRunning():
            self._closing = True
            self._stop_worker()
            event.ignore()
            return
        event.accept()
