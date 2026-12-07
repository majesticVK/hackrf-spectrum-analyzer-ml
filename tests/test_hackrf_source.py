"""Tests for the receive-only native libhackrf source."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np

from engines.data_source import DataSource
from engines.hackrf_source import HackRFSource, _HackRFTransfer, _NativeHackRF


class FakeFunction:
    def __init__(self, fn=None, default=0):
        self.fn = fn
        self.default = default
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.fn(*args) if self.fn else self.default


class FakeDLL:
    def __init__(self):
        self.sample_rate = None
        self.frequency = None
        self.started = False
        self.buffer = None
        self.callback = None

        self.hackrf_init = FakeFunction()
        self.hackrf_exit = FakeFunction()
        self.hackrf_close = FakeFunction()
        self.hackrf_stop_rx = FakeFunction()
        self.hackrf_is_streaming = FakeFunction(default=1)
        self.hackrf_error_name = FakeFunction(
            lambda _code: b"HACKRF_ERROR_TEST"
        )
        self.hackrf_open = FakeFunction(self._open)
        self.hackrf_set_sample_rate = FakeFunction(self._set_rate)
        self.hackrf_set_freq = FakeFunction(self._set_freq)
        self.hackrf_set_baseband_filter_bandwidth = FakeFunction()
        self.hackrf_set_lna_gain = FakeFunction()
        self.hackrf_set_vga_gain = FakeFunction()
        self.hackrf_set_amp_enable = FakeFunction()
        self.hackrf_start_rx = FakeFunction(self._start_rx)

    def _open(self, ptr):
        ptr._obj.value = 123
        return 0

    def _set_rate(self, _device, rate):
        self.sample_rate = float(rate.value if hasattr(rate, "value") else rate)
        return 0

    def _set_freq(self, _device, freq):
        self.frequency = int(freq.value if hasattr(freq, "value") else freq)
        return 0

    def _start_rx(self, _device, callback, _ctx):
        self.callback = callback
        # Deliver one native CS8 I/Q block immediately.
        iq = np.tile(np.array([32, -16], dtype=np.int8), 128)
        self.buffer = (ctypes.c_uint8 * iq.size).from_buffer_copy(iq.tobytes())
        transfer = _HackRFTransfer(
            device=123,
            buffer=ctypes.cast(self.buffer, ctypes.POINTER(ctypes.c_uint8)),
            buffer_length=iq.size,
            valid_length=iq.size,
            rx_ctx=None,
            tx_ctx=None,
        )
        callback(ctypes.pointer(transfer))
        self.started = True
        return 0


class FakeNative:
    CALLBACK = _NativeHackRF.CALLBACK

    def __init__(self, _library_path=None):
        self.dll = FakeDLL()

    def check(self, code, _operation):
        assert int(code) == 0


def test_hackrf_source_implements_data_source_protocol() -> None:
    assert isinstance(HackRFSource.__new__(HackRFSource), DataSource)


def test_native_source_configures_receive_only_and_returns_iq(monkeypatch) -> None:
    monkeypatch.setattr(
        "engines.hackrf_source._NativeHackRF",
        FakeNative,
    )
    source = HackRFSource(
        center_frequency_hz=915e6,
        sample_rate_hz=1e6,  # Hardware floor should clamp to 2 MS/s.
        gain_db=12,
    )
    try:
        frame = source.read_samples(128)
        assert frame.samples.dtype == np.complex64
        assert frame.samples.size == 128
        assert frame.sample_rate_hz == 2e6
        assert frame.center_frequency_hz == 915e6
        assert np.allclose(frame.samples.real, 0.25)
        assert np.allclose(frame.samples.imag, -0.125)
    finally:
        source.close()


def test_filter_bandwidth_never_exceeds_sample_rate() -> None:
    assert HackRFSource._choose_filter_bandwidth(2e6, None) == 1_750_000
    assert HackRFSource._choose_filter_bandwidth(10e6, None) == 7_000_000
    assert HackRFSource._choose_filter_bandwidth(20e6, None) == 15_000_000


def test_probe_preserves_access_errors(monkeypatch):
    import pytest
    from engines.hackrf_source import enumerate_hackrf, HackRFUnavailableError
    native = FakeNative()
    native.dll.hackrf_open = FakeFunction(default=-1000)
    native.error_text = lambda code: 'Access denied'
    native.check = lambda code, operation: _NativeHackRF.check(native, code, operation)
    monkeypatch.setattr('engines.hackrf_source._NativeHackRF', lambda _: native)
    with pytest.raises(HackRFUnavailableError, match='Access denied'):
        enumerate_hackrf()
    native.dll.hackrf_open = FakeFunction(default=-5)
    assert enumerate_hackrf() == []


def test_timeout_distinguishes_startup_and_stalled_stream(monkeypatch):
    import queue
    import pytest
    monkeypatch.setattr('engines.hackrf_source._NativeHackRF', FakeNative)
    source = HackRFSource(915e6, 2e6)
    try:
        source.read_samples(128)
        def empty(**kwargs):
            raise queue.Empty
        monkeypatch.setattr(source._queue, 'get', empty)
        with pytest.raises(RuntimeError, match='IQ delivery stalled.*received 128 samples'):
            source.read_samples(128)
        source._received_samples = 0
        with pytest.raises(RuntimeError, match='No IQ samples arrived after RX startup'):
            source.read_samples(128)
        def callback_fails(**kwargs):
            source._stream_error = ValueError('conversion failed')
            raise queue.Empty
        monkeypatch.setattr(source._queue, 'get', callback_fails)
        with pytest.raises(RuntimeError, match='RX callback failed: conversion failed'):
            source.read_samples(128)
    finally:
        source.close()


def test_latest_preview_ignores_old_pending_samples(monkeypatch):
    monkeypatch.setattr('engines.hackrf_source._NativeHackRF', FakeNative)
    with HackRFSource(915e6, 2e6, queue_blocks=4) as source:
        source.read_samples(32)  # Leave most of the old block pending.
        source._native.dll._start_rx(None, source._callback, None)
        first = source.read_latest_samples(32)
        assert first.sample_index == 224
        assert first.samples.size == 32
        assert first.received_at_monotonic is not None
        source._native.dll._start_rx(None, source._callback, None)
        second = source.read_latest_samples(32)
        assert second.sample_index == 352
        assert second.discontinuity
        assert source.skipped_samples == 320
