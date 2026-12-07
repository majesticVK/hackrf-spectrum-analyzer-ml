"""Background orchestration for the receive-only HackRF RF pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
import time

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from config.receiver_config import ReceiverConfig, fft_size_for_rbw
from engines.detection_engine import DetectedSignal, SignalDetectionEngine
from engines.data_source import IQFrame
from engines.dataset_storage import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_MINIMUM_FREE_GB,
    DEFAULT_SAMPLES_PER_CAPTURE,
    IQDatasetSessionWriter,
    safe_label,
)
from engines.fft_engine import FFTSpectrumEngine
from engines.measurement_engine import MeasurementEngine, SpectrumMeasurements
from engines.rf_analysis_engine import FeatureSet, RFAnalysisEngine
from engines.hackrf_source import HackRFSource
from engines.waterfall_engine import WaterfallEngine


# Kept as an import-compatible name for the GUI/tests. ReceiverConfig is the
# central model shared by the controls, worker, source, FFT, and display axis.
ProcessingConfig = ReceiverConfig


@dataclass(frozen=True)
class ProcessingResult:
    """One complete pipeline snapshot emitted from the worker to the GUI."""

    timestamp_s: float
    center_frequency_hz: float
    sample_rate_hz: float
    fft_size: int
    frequency_offsets_hz: np.ndarray
    power_spectrum_db: np.ndarray
    display_power_spectrum_db: np.ndarray
    waterfall_db: np.ndarray
    measurements: SpectrumMeasurements
    detections: tuple[DetectedSignal, ...]
    features: tuple[FeatureSet, ...]
    processing_time_ms: float
    processing_fps: float
    configuration: ReceiverConfig
    revision: int = 0
    dropped_blocks: int = 0
    received_at_monotonic: float | None = None
    completed_at_monotonic: float = 0.0
    skipped_samples: int = 0
    prediction: object | None = None


class ProcessingWorker(QThread):
    """Run the source-to-analysis pipeline without blocking the Qt GUI thread."""

    result_ready = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    processing_error = pyqtSignal(str)
    recording_status = pyqtSignal(object)
    recording_error = pyqtSignal(str)
    classifier_error = pyqtSignal(str)

    def __init__(self, config: ProcessingConfig) -> None:
        super().__init__()
        self._config = config
        self._config_lock = Lock()
        self._stop_requested = Event()
        self._reset_requested = Event()
        self._rebuild_requested = True
        self._revision = 0
        self._latest_result: ProcessingResult | None = None
        self._classifier = None
        self._recording_requested = False
        self._recording_label = "unlabeled"
        self._recording_output_root = DEFAULT_DATASET_ROOT
        self._recording_samples_per_capture = DEFAULT_SAMPLES_PER_CAPTURE
        self._recording_minimum_free_gb = DEFAULT_MINIMUM_FREE_GB

    def update_config(self, config: ProcessingConfig) -> int:
        """Safely apply a GUI configuration change on the next worker iteration."""

        with self._config_lock:
            rebuild_fields = (
                "center_frequency_hz", "sample_rate_hz", "fft_size", "gain_db",
                "window_type", "average_frames", "waterfall_history",
                "lna_gain_db", "vga_gain_db", "amp_enabled",
            )
            if any(getattr(config, field) != getattr(self._config, field) for field in rebuild_fields):
                self._rebuild_requested = True
            self._config = config
            self._revision += 1
            return self._revision

    def request_reset(self) -> int:
        with self._config_lock:
            self._revision += 1
            self._rebuild_requested = True
            return self._revision

    def take_latest_result(self) -> ProcessingResult | None:
        """A single-slot mailbox prevents a slow GUI accumulating large arrays."""
        with self._config_lock:
            result, self._latest_result = self._latest_result, None
            return result

    def stop(self) -> None:
        self._stop_requested.set()

    def set_classifier(self, classifier: object | None) -> None:
        """Attach (or clear with None) a live signal-type classifier."""
        self._classifier = classifier

    def clear_classifier(self) -> None:
        self._classifier = None

    @staticmethod
    def _classification_iq(source, classifier, fallback):
        """Prefer a fresh contiguous window matching the model's training length.

        The display FFT block is far shorter than the window the model trained
        on, so classifying it directly gives unreliable labels -- especially for
        bursty, frequency-hopping signals (Bluetooth, RC drone) whose duty cycle
        only shows over tens of milliseconds. Assemble a long contiguous window
        from the source's rolling history; fall back to the display frame if that
        is unavailable or has not filled yet.
        """
        window = int(getattr(classifier, "window_samples", 0) or 0)
        if window <= fallback.size:
            return fallback
        recent = getattr(source, "read_recent_window", None)
        if recent is not None:
            try:
                samples = recent(window).samples
                if samples.size > fallback.size:
                    return samples
            except Exception:
                return fallback
        return fallback

    def request_recording(
        self,
        enabled: bool,
        label: str = "unlabeled",
        *,
        output_root: Path | None = None,
        samples_per_capture: int = DEFAULT_SAMPLES_PER_CAPTURE,
        minimum_free_gb: float = DEFAULT_MINIMUM_FREE_GB,
    ) -> None:
        """Start or stop recording on the worker thread using the current RX stream."""
        cleaned_label = label.strip() or "unlabeled"
        if enabled:
            safe_label(cleaned_label)
            if samples_per_capture <= 0:
                raise ValueError("samples_per_capture must be positive.")
        with self._config_lock:
            if enabled and samples_per_capture < self._config.fft_size:
                raise ValueError(
                    f"Recording windows must contain at least {self._config.fft_size:,} samples "
                    "for the current FFT."
                )
            self._recording_requested = bool(enabled)
            self._recording_label = cleaned_label
            if output_root is not None:
                self._recording_output_root = Path(output_root)
            self._recording_samples_per_capture = int(samples_per_capture)
            self._recording_minimum_free_gb = float(minimum_free_gb)

    def run(self) -> None:
        source = None
        recorder: IQDatasetSessionWriter | None = None
        timestamp_s = 0.0
        peak_trace: np.ndarray | None = None
        last_wall_time: float | None = None
        was_holding = False
        last_classify_at: float | None = None
        try:
            self.status_changed.emit("CONNECTING")
            while not self._stop_requested.is_set():
                with self._config_lock:
                    config = self._config
                    revision = self._revision
                    rebuild = self._rebuild_requested
                    self._rebuild_requested = False
                    recording_requested = self._recording_requested
                    recording_label = self._recording_label
                    recording_output_root = self._recording_output_root
                    recording_samples = self._recording_samples_per_capture
                    recording_minimum_free_gb = self._recording_minimum_free_gb

                if rebuild or self._reset_requested.is_set():
                    self._reset_requested.clear()
                    if recorder is not None:
                        self.recording_status.emit(recorder.close())
                        recorder = None
                    if source is not None:
                        source.close()
                    (
                        source,
                        fft_engine,
                        measurement_engine,
                        detection_engine,
                        analysis_engine,
                        waterfall_engine,
                        config,
                    ) = self._build_pipeline(config)
                    with self._config_lock:
                        if revision == self._revision:
                            self._config = config
                    timestamp_s = 0.0
                    peak_trace = None
                    last_wall_time = None
                    self.status_changed.emit("HOLD" if config.hold else "RUNNING")

                recorder_changed = recorder is not None and (
                    not recording_requested
                    or recorder.label != recording_label
                    or recorder.output_root != Path(recording_output_root).resolve()
                )
                if recorder_changed:
                    self.recording_status.emit(recorder.close())
                    recorder = None

                if recording_requested and recorder is None:
                    try:
                        recorder = IQDatasetSessionWriter(
                            recording_output_root,
                            label=recording_label,
                            center_frequency_hz=config.center_frequency_hz,
                            requested_sample_rate_hz=config.sample_rate_hz,
                            lna_gain_db=config.lna_gain_db,
                            vga_gain_db=config.vga_gain_db,
                            amp_enabled=config.amp_enabled,
                            band_name=config.preset_name,
                            samples_per_capture=recording_samples,
                            minimum_free_gb=recording_minimum_free_gb,
                        )
                        self.recording_status.emit(recorder.status)
                    except Exception as error:
                        with self._config_lock:
                            self._recording_requested = False
                        self.recording_error.emit(f"Could not start IQ recording: {error}")

                if config.hold:
                    if not was_holding:
                        self.status_changed.emit("HOLD")
                        was_holding = True
                    self._stop_requested.wait(0.03)
                    continue
                if was_holding:
                    if hasattr(source, "discard_buffer"):
                        source.discard_buffer()
                    self.status_changed.emit("RUNNING")
                    was_holding = False

                started_at = time.perf_counter()
                live_preview = getattr(self, "preview_mode", False)
                sequential_recording = live_preview and recorder is not None
                if sequential_recording:
                    recording_frame = source.read_samples(recorder.samples_per_capture)
                    try:
                        recorder.write_frame(
                            recording_frame,
                            dropped_blocks=getattr(source, "dropped_blocks", 0),
                        )
                        self.recording_status.emit(recorder.status)
                    except Exception as error:
                        self.recording_status.emit(recorder.close(interrupted=True))
                        recorder = None
                        with self._config_lock:
                            self._recording_requested = False
                        self.recording_error.emit(f"IQ recording stopped: {error}")
                    tail_start = (
                        None
                        if recording_frame.sample_index is None
                        else recording_frame.sample_index + recording_frame.samples.size - fft_engine.fft_size
                    )
                    iq_frame = IQFrame(
                        samples=recording_frame.samples[-fft_engine.fft_size:].copy(),
                        sample_rate_hz=recording_frame.sample_rate_hz,
                        center_frequency_hz=recording_frame.center_frequency_hz,
                        sample_index=tail_start,
                        discontinuity=recording_frame.discontinuity,
                        received_at_monotonic=time.monotonic(),
                    )
                else:
                    iq_frame = (source.read_latest_samples(fft_engine.fft_size) if live_preview
                                else source.read_samples(fft_engine.fft_size))
                if iq_frame.discontinuity:
                    if not live_preview or sequential_recording:
                        fft_engine.reset_averaging()
                    analysis_engine.clear()
                    # Preview intentionally samples recent blocks. Keep visual
                    # history, but never infer continuous burst timing over gaps.
                    if not live_preview or sequential_recording:
                        waterfall_engine.clear()
                        peak_trace = None
                if iq_frame.sample_index is not None:
                    timestamp_s = iq_frame.sample_index / iq_frame.sample_rate_hz
                # HackRF is a zero-IF receiver: LO leakage and residual I/Q DC
                # offset create a large false spike at 0 Hz (the center
                # frequency). Subtract the block mean so the peak marker,
                # detector, channel window, and candidate list lock onto real
                # signals instead of the DC bin. Recording keeps the raw IQ.
                fft_samples = iq_frame.samples - iq_frame.samples.mean()
                frequency_offsets_hz, power_spectrum_db = fft_engine.process(fft_samples)

                peak_bin = int(np.argmax(power_spectrum_db))
                peak_offset_hz = float(frequency_offsets_hz[peak_bin])
                channel_half_width_hz = config.channel_bandwidth_hz / 2.0
                channel_region = (
                    peak_offset_hz - channel_half_width_hz,
                    peak_offset_hz + channel_half_width_hz,
                )
                measurements = measurement_engine.measure(
                    frequency_offsets_hz, power_spectrum_db, channel_region, peak_index=peak_bin
                )
                detections = tuple(detection_engine.detect(frequency_offsets_hz, power_spectrum_db))
                features = tuple(
                    analysis_engine.update(
                        detections,
                        frequency_offsets_hz,
                        power_spectrum_db,
                        timestamp_s=timestamp_s,
                    )
                )
                waterfall_row = power_spectrum_db
                if getattr(self, "preview_mode", False) and waterfall_row.size > 1024:
                    waterfall_row = waterfall_row.reshape(1024, -1).max(axis=1)
                waterfall_engine.add_frame(waterfall_row)

                if config.peak_trace_enabled:
                    peak_trace = (
                        power_spectrum_db.copy()
                        if peak_trace is None
                        else np.maximum(peak_trace, power_spectrum_db)
                    )
                    display_power_spectrum_db = peak_trace
                else:
                    peak_trace = None
                    display_power_spectrum_db = power_spectrum_db

                # Optional live signal-type classification, throttled so it
                # never blocks the real-time spectrum. Any failure disables it
                # once rather than repeating the error every frame.
                prediction = None
                classifier = self._classifier
                if classifier is not None:
                    now_clf = time.monotonic()
                    if last_classify_at is None or now_clf - last_classify_at >= 0.7:
                        last_classify_at = now_clf
                        try:
                            prediction = classifier.predict(
                                self._classification_iq(source, classifier, iq_frame.samples)
                            )
                        except Exception as error:
                            self._classifier = None
                            self.classifier_error.emit(f"Live classification stopped: {error}")

                processing_time_s = time.perf_counter() - started_at
                now = time.perf_counter()
                fps = 0.0 if last_wall_time is None else 1.0 / max(now - last_wall_time, 1e-9)
                last_wall_time = now
                result = ProcessingResult(
                        timestamp_s=timestamp_s,
                        center_frequency_hz=iq_frame.center_frequency_hz,
                        sample_rate_hz=iq_frame.sample_rate_hz,
                        fft_size=fft_engine.fft_size,
                        frequency_offsets_hz=frequency_offsets_hz,
                        power_spectrum_db=power_spectrum_db,
                        display_power_spectrum_db=display_power_spectrum_db,
                        waterfall_db=waterfall_engine.get_waterfall(),
                        measurements=measurements,
                        detections=detections,
                        features=features,
                        processing_time_ms=processing_time_s * 1_000.0,
                        processing_fps=fps,
                        configuration=config,
                        revision=revision,
                        dropped_blocks=getattr(source, "dropped_blocks", 0),
                        received_at_monotonic=iq_frame.received_at_monotonic,
                        completed_at_monotonic=time.monotonic(),
                        skipped_samples=getattr(source, "skipped_samples", 0),
                        prediction=prediction,
                    )
                with self._config_lock:
                    current = revision == self._revision and not self._stop_requested.is_set()
                    if current:
                        self._latest_result = result
                if current:
                    self.result_ready.emit(result)
                timestamp_s += fft_engine.fft_size / iq_frame.sample_rate_hz
                interval_s = config.dwell_ms / 1_000.0
                if getattr(self, "preview_mode", False):
                    interval_s = max(interval_s, 1 / 60)
                remaining_dwell_s = max(0.0, interval_s - (time.perf_counter() - started_at))
                self._stop_requested.wait(remaining_dwell_s)
        except Exception as error:
            self.processing_error.emit(f"Processing pipeline stopped: {error}")
        finally:
            try:
                if recorder is not None:
                    self.recording_status.emit(recorder.close())
                if source is not None:
                    source.close()
            finally:
                self.status_changed.emit("STOPPED")

    @staticmethod
    def _build_pipeline(
        config: ProcessingConfig,
    ) -> tuple[object, FFTSpectrumEngine, MeasurementEngine, SignalDetectionEngine, RFAnalysisEngine, WaterfallEngine, ProcessingConfig]:
        source = HackRFSource(
            center_frequency_hz=config.center_frequency_hz,
            sample_rate_hz=config.sample_rate_hz,
            gain_db=config.gain_db,
        )
        # HackRF has a real hardware sample-rate floor. Use the rate the
        # device actually accepted so the FFT axis is never fabricated.
        effective_config = replace(
            config, sample_rate_hz=source.sample_rate_hz,
            gain_db=source.gain_db,
            fft_size=fft_size_for_rbw(source.sample_rate_hz, config.requested_rbw_hz),
        )

        sample_rate_hz = effective_config.sample_rate_hz
        fft_size = effective_config.fft_size
        frame_duration_s = fft_size / sample_rate_hz
        fft = FFTSpectrumEngine(fft_size, sample_rate_hz, window=effective_config.window_type, average_frames=effective_config.average_frames)
        return (
            source,
            fft,
            MeasurementEngine(occupied_power_percent=0.99, detection_threshold_db=10.0, enbw_bins=fft.enbw_bins),
            SignalDetectionEngine(
                detection_threshold_db=20.0,
                minimum_bandwidth_hz=2.0 * sample_rate_hz / fft_size,
            ),
            RFAnalysisEngine(
                frame_duration_s=frame_duration_s,
                association_tolerance_hz=10_000.0,
                max_track_gap_s=1.0,
            ),
            WaterfallEngine(history_length=effective_config.waterfall_history),
            effective_config,
        )
