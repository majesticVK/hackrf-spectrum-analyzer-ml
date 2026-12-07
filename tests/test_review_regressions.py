"""Regression checks for the September 2026 project review."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import time
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from config.receiver_config import ReceiverConfig
from engines.fft_engine import FFTSpectrumEngine
from engines.measurement_engine import MeasurementEngine
from engines.hackrf_source import HackRFSource
from gui.main_window import MainWindow
from gui.processing_worker import ProcessingWorker
from test_hackrf_source import FakeNative


def test_window_corrected_channel_power_matches_time_domain_tone():
    for window in ("rectangular", "hann", "hamming", "blackman"):
        fft = FFTSpectrumEngine(1024, 1024, window=window)
        samples = 0.5 * np.exp(2j * np.pi * 128 * np.arange(1024) / 1024)
        frequencies, power = fft.process(samples)
        result = MeasurementEngine(enbw_bins=fft.enbw_bins).measure(frequencies, power, (-512, 511))
        assert result.channel_power_db == pytest.approx(10 * np.log10(0.25), abs=1e-8)


def test_hardware_effective_config_persists_across_frames(monkeypatch):
    app = QApplication.instance() or QApplication([])

    class FakeSource:
        sample_rate_hz = 2e6
        gain_db = 12.0
        def __init__(self, **kwargs):
            self.center_frequency_hz = kwargs["center_frequency_hz"]
        def read_samples(self, count):
            from engines.data_source import IQFrame
            return IQFrame(np.ones(count, dtype=np.complex64), self.sample_rate_hz, self.center_frequency_hz)
        def close(self):
            pass

    monkeypatch.setattr("gui.processing_worker.HackRFSource", FakeSource)
    worker = ProcessingWorker(ReceiverConfig(gain_db=13, dwell_ms=1, waterfall_history=20))
    results = []
    worker.result_ready.connect(results.append)
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while len(results) < 3 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
    finally:
        worker.stop()
        assert worker.wait(3000)
    assert len(results) >= 3
    for result in results:
        assert result.configuration.sample_rate_hz == result.sample_rate_hz == 2e6
        assert result.configuration.gain_db == 12
        assert result.fft_size == 16384
    latest = worker.take_latest_result()
    assert latest is not None
    assert worker.take_latest_result() is None


def test_old_snapshot_cannot_revert_new_controls():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_start=False)
    try:
        config = window.controls.config
        window._expected_revision = 3
        # Rejection must happen before touching any other snapshot field.
        from types import SimpleNamespace
        window._on_result(SimpleNamespace(revision=2, configuration=replace(config, center_frequency_hz=433e6)))
        assert window.controls.config == config
    finally:
        window.close()
        app.processEvents()


def test_close_waits_for_worker_without_destroying_running_thread():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_start=False)
    class SlowWorker:
        def isRunning(self): return True
        def stop(self): self.stopped = True
    worker = SlowWorker()
    window._worker = worker
    from PyQt6.QtGui import QCloseEvent
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert worker.stopped
    window._worker = None
    window.close()
    app.processEvents()


def test_hardware_gap_never_splices_disconnected_iq(monkeypatch):
    monkeypatch.setattr("engines.hackrf_source._NativeHackRF", FakeNative)
    source = HackRFSource(915e6, 2e6)
    try:
        first = source.read_samples(64)
        assert first.sample_index == 0 and not first.discontinuity
        # 64 samples remain at index 64. Next block starts after a gap.
        source._queue.put_nowait((1000, np.full(256, 0.75 + 0j, dtype=np.complex64)))
        frame = source.read_samples(128)
        assert frame.sample_index == 1000 and frame.discontinuity
        assert np.all(frame.samples == 0.75)
        next_frame = source.read_samples(128)
        assert next_frame.sample_index == 1128 and not next_frame.discontinuity
    finally:
        source.close()


def test_queue_overflow_is_reported(monkeypatch):
    monkeypatch.setattr("engines.hackrf_source._NativeHackRF", FakeNative)
    source = HackRFSource(915e6, 2e6, queue_blocks=4)
    try:
        for _ in range(8):
            source._native.dll._start_rx(None, source._callback, None)
        assert source.dropped_blocks == 5
        assert source.read_samples(128).sample_index == 5 * 128
    finally:
        source.close()


@pytest.mark.parametrize("field", ["sample_rate_hz", "gain_db", "requested_rbw_hz"])
def test_nonfinite_receiver_config_is_rejected(field):
    with pytest.raises(ValueError, match="finite"):
        replace(ReceiverConfig(), **{field: float("nan")})


def test_degenerate_hann_is_rejected():
    with pytest.raises(ValueError, match="too small"):
        FFTSpectrumEngine(2, 1024, window="hann")


def test_classification_window_prefers_full_contiguous_window():
    from types import SimpleNamespace
    from gui.processing_worker import ProcessingWorker

    fallback = np.zeros(4096, dtype=np.complex64)

    class Model:
        window_samples = 131_072

    class Source:
        def read_recent_window(self, count):
            return SimpleNamespace(samples=np.ones(count, dtype=np.complex64))

    # Model wants more than the display frame holds -> assemble a long window
    # from the source's rolling history.
    full = ProcessingWorker._classification_iq(Source(), Model(), fallback)
    assert full.size == 131_072 and bool(np.all(full == 1))

    # Display frame already large enough -> use it as-is.
    class SmallModel:
        window_samples = 1024
    assert ProcessingWorker._classification_iq(Source(), SmallModel(), fallback) is fallback

    # History not filled yet (shorter than the display frame) -> keep fallback.
    class ShortSource:
        def read_recent_window(self, count):
            return SimpleNamespace(samples=np.ones(2000, dtype=np.complex64))
    assert ProcessingWorker._classification_iq(ShortSource(), Model(), fallback) is fallback

    # Reader failure or missing reader -> graceful fallback.
    class FailingSource:
        def read_recent_window(self, count):
            raise RuntimeError("no block available")
    assert ProcessingWorker._classification_iq(FailingSource(), Model(), fallback) is fallback

    class NoReader:
        pass
    assert ProcessingWorker._classification_iq(NoReader(), Model(), fallback) is fallback
