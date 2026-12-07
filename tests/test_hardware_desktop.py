"""RX-only desktop regressions; test IQ is confined to the mocked USB boundary."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
import time
from dataclasses import replace
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication
from config.hardware_presets import HARDWARE_BANDS, hardware_preset
from engines.data_source import IQFrame
from engines.hackrf_source import HackRFSource, HackRFUnavailableError
from gui.hardware_controls import HardwareControls
from gui.hardware_worker import HardwareWorker
from gui.main_window import MainWindow
from test_hackrf_source import FakeNative

@pytest.fixture
def app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()

class MockRX:
    instances = []
    def __init__(self, **settings):
        self.settings = settings
        self.sample_rate_hz = settings["sample_rate_hz"]
        self.center_frequency_hz = settings["center_frequency_hz"]
        self.gain_db = settings["gain_db"]
        self.index = 0
        self.closed = False
        self.discarded = False
        self.instances.append(self)
    def read_samples(self, count):
        # Exact bin-centred tone for deterministic wiring checks, never used by the application.
        samples = (0.1*np.exp(2j*np.pi*100*np.arange(count)/count)).astype(np.complex64)
        result = IQFrame(samples, self.sample_rate_hz, self.center_frequency_hz, sample_index=self.index)
        self.index += count
        return result
    read_latest_samples = read_samples
    def discard_buffer(self): self.discarded = True
    def close(self): self.closed = True

def pump(app, predicate, timeout=3):
    deadline = time.monotonic()+timeout
    while not predicate() and time.monotonic()<deadline:
        app.processEvents(); time.sleep(0.005)
    assert predicate(), "Qt processing condition timed out"

def test_desktop_defaults_to_hardware(app):
    window = MainWindow(auto_start=False)
    try:
        assert window.controls.config.sample_rate_hz == 10e6
        assert window.source_status.text().startswith("HackRF")
    finally: window.close()

def test_no_receiver_produces_error_without_fake_results(app, monkeypatch):
    def missing(**kwargs): raise HackRFUnavailableError("No HackRF attached")
    monkeypatch.setattr("gui.hardware_worker.HackRFSource", missing)
    worker = HardwareWorker(hardware_preset())
    errors, results = [], []
    worker.processing_error.connect(errors.append)
    worker.result_ready.connect(results.append)
    worker.start()
    try:
        pump(app, lambda: bool(errors))
        assert worker.wait(3000)
        assert not results
        assert worker.take_latest_result() is None
    finally: worker.stop(); worker.wait(3000)

def test_every_button_propagates_hardware_settings_and_resets_hold(app):
    controls = HardwareControls(hardware_preset())
    updates = []
    controls.configuration_changed.connect(updates.append)
    try:
        for band in [*HARDWARE_BANDS, "2.4 GHz", "915 MHz", "2.4 GHz"]:
            controls.hold.setChecked(True)
            controls.peak.setChecked(True)
            controls.band_buttons[band].click()
            config = updates[-1]
            assert config.center_frequency_hz == HARDWARE_BANDS[band]
            assert 8e6 <= config.sample_rate_hz <= 20e6
            assert not config.hold and not config.peak_trace_enabled
            assert controls.frequency.value()*1e6 == config.center_frequency_hz
            assert band in controls.dataset_band.text()
    finally: controls.close()

def test_span_gain_and_window_values_match_the_active_config(app):
    controls = HardwareControls(hardware_preset())
    try:
        controls.span.setValue(100) # constrained to actual hardware capability
        controls.lna.setCurrentIndex(4)
        controls.vga.setCurrentIndex(10)
        controls.amp.setChecked(True)
        controls.window.setCurrentText("hamming")
        c = controls.config
        assert c.sample_rate_hz == controls.span.value()*1e6 == 20e6
        assert c.lna_gain_db == 32 and c.vga_gain_db == 20
        assert c.amp_enabled and c.gain_db == 52
        assert c.window_type == "hamming"
        assert c.frequency_resolution_hz == c.sample_rate_hz/c.fft_size
    finally: controls.close()

def test_native_lna_vga_amp_reach_the_rx_api(monkeypatch):
    monkeypatch.setattr("engines.hackrf_source._NativeHackRF", FakeNative)
    with HackRFSource(2450e6, 10e6, lna_gain_db=24, vga_gain_db=20, amp_enabled=True) as source:
        calls = {}
        for field in ("lna_gain", "vga_gain", "amp_enable"):
            getattr(source._native.dll, "hackrf_set_"+field).fn = lambda _device, value, f=field: calls.setdefault(f, value.value) * 0
        source._configure(2450e6, 10e6, 44, None)
        assert calls == {"lna_gain":24, "vga_gain":20, "amp_enable":1}

def test_worker_retunes_and_resumes_without_stale_band_rows(app, monkeypatch):
    MockRX.instances.clear()
    monkeypatch.setattr("gui.hardware_worker.HackRFSource", MockRX)
    config = replace(hardware_preset(), dwell_ms=10)
    worker = HardwareWorker(config)
    results, errors = [], []
    worker.result_ready.connect(results.append)
    worker.processing_error.connect(errors.append)
    worker.start()
    try:
        pump(app, lambda: bool(results))
        for name in ["915 MHz", "2.4 GHz", "433 MHz", "5.8 GHz"]:
            config = replace(hardware_preset(name), dwell_ms=10)
            revision = worker.update_config(config)
            pump(app, lambda: any(r.revision == revision for r in results))
            result = next(r for r in results if r.revision == revision)
            assert result.configuration == config
            assert result.center_frequency_hz == HARDWARE_BANDS[name]
            assert result.waterfall_db.shape == (1, min(1024, config.fft_size))
            assert result.measurements.peak_frequency_hz == pytest.approx(100*config.frequency_resolution_hz)
            assert result.detections and result.features
            assert all(f.duration_s <= config.fft_size/config.sample_rate_hz*1.01 for f in result.features)
        worker.update_config(replace(config, hold=True))
        time.sleep(0.06); app.processEvents()
        worker.update_config(replace(config, hold=False))
        pump(app, lambda: MockRX.instances[-1].discarded)
        assert not errors
    finally:
        worker.stop(); assert worker.wait(3000)
    assert all(s.closed for s in MockRX.instances)

def test_main_window_renders_rx_and_rejects_old_results(app, monkeypatch):
    monkeypatch.setattr("gui.hardware_worker.HackRFSource", MockRX)
    window = MainWindow(auto_start=False)
    try:
        window.show(); window._start_worker()
        pump(app, lambda: window._displayed_configuration is not None)
        window.controls.peak.setChecked(True)
        pump(app, lambda: window.spectrum._hold_curve.isVisible())
        x, power = window.spectrum._curve.getData()
        assert x.size and power.size
        window.controls.band_buttons["915 MHz"].click()
        pump(app, lambda: window._displayed_configuration.center_frequency_hz == 915e6)
        x, _ = window.spectrum._curve.getData()
        assert 909 < x[0] < 911
        assert "Simulation" not in window.windowTitle()
    finally:
        window._stop_worker()
        if window._worker: assert window._worker.wait(3000)
        window.close(); app.processEvents()


def test_preview_gaps_preserve_waterfall_history(app, monkeypatch):
    class GappedRX(MockRX):
        def read_latest_samples(self, count):
            result = self.read_samples(count)
            self.index += count * 30
            return replace(result, discontinuity=True)
    monkeypatch.setattr('gui.hardware_worker.HackRFSource', GappedRX)
    worker = HardwareWorker(hardware_preset())
    results=[]
    worker.result_ready.connect(results.append)
    worker.start()
    try:
        pump(app, lambda: len(results) >= 4)
        assert results[3].waterfall_db.shape == (4, 1024)
        assert results[3].features[0].duration_s <= results[3].fft_size/results[3].sample_rate_hz*1.01
    finally:
        worker.stop(); assert worker.wait(3000)


def test_gui_record_button_uses_live_worker_and_writes_dataset(app, monkeypatch, tmp_path):
    MockRX.instances.clear()
    monkeypatch.setattr("gui.hardware_worker.HackRFSource", MockRX)
    config = hardware_preset()
    worker = HardwareWorker(config)
    statuses, errors = [], []
    worker.recording_status.connect(statuses.append)
    worker.recording_error.connect(errors.append)
    worker.request_recording(
        True,
        "wifi channel 6",
        output_root=tmp_path / "dataset",
        samples_per_capture=config.fft_size,
        minimum_free_gb=0,
    )
    worker.start()
    try:
        pump(app, lambda: any(s.active and s.completed_capture_count >= 2 for s in statuses))
        worker.request_recording(False, "wifi channel 6")
        pump(app, lambda: any(not s.active for s in statuses))
        assert not errors
        assert len(MockRX.instances) == 1
        assert len(list((tmp_path / "dataset").rglob("iq_*.npy"))) >= 2
        assert (tmp_path / "dataset/manifest.jsonl").is_file()
    finally:
        worker.stop(); assert worker.wait(3000)


def test_record_control_emits_label_and_reflects_state(app):
    controls = HardwareControls(hardware_preset())
    requests = []
    clean_requests = []
    controls.recording_requested.connect(lambda active, label: requests.append((active, label)))
    controls.cleaning_requested.connect(lambda: clean_requests.append(True))
    try:
        controls.dataset_label.setText("drone remote")
        controls.record.click()
        assert requests[-1] == (True, "drone remote")
        controls.set_recording_state(True, captures=3, stored_bytes=24 * 1024**2)
        assert "3" in controls.record.text() and "24 MiB" in controls.record.text()
        assert not controls.clean.isEnabled()
        controls.set_recording_state(False)
        controls.clean.click()
        assert clean_requests == [True]
        controls.set_cleaning_state(True)
        assert not controls.record.isEnabled() and "CLEANING" in controls.clean.text()
        controls.set_cleaning_state(False, "CLEANED 3/3")
        assert "3/3" in controls.clean.text()
    finally:
        controls.close()


def test_cleaning_summary_updates_gui_button(app, tmp_path):
    window = MainWindow(auto_start=False)
    try:
        window._cleaning_output = "Audited 4/4 captures\n" + json.dumps({
            "accepted_capture_count": 3,
            "input_capture_count": 4,
            "output_directory": str(tmp_path / "cleaned"),
        })
        window._cleaning_finished(0, None)
        assert window.controls.clean.text() == "CLEANED 3/4"
        assert str(tmp_path / "cleaned") in window.controls.clean.toolTip()
    finally:
        window.close()
