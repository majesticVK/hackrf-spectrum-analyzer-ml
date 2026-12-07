"""Offline absolute-frequency reconstruction from saved complex IQ."""

from __future__ import annotations

import numpy as np

from tools.analyze_recorded_iq import analyze_capture


def test_saved_tone_reports_absolute_rf_frequency(tmp_path):
    sample_rate_hz = 10_000_000.0
    tuned_center_hz = 2_450_000_000.0
    tone_offset_hz = 1_000_000.0
    count = 131_072
    time = np.arange(count) / sample_rate_hz
    samples = np.exp(2j * np.pi * tone_offset_hz * time).astype(np.complex64)
    path = tmp_path / "iq_000000.npy"
    np.save(path, samples)
    record = {
        "iq_path": path.name,
        "sample_rate_hz": sample_rate_hz,
        "center_frequency_hz": tuned_center_hz,
        "session_id": "test-session",
        "capture_id": "000000",
    }

    detections = analyze_capture(record, tmp_path, frame_count=8)

    assert detections
    strongest = detections[0]
    assert abs(strongest["peak_frequency_mhz"] - 2451.0) < 0.01
    assert strongest["band_name"] == "2.4 GHz"
    assert strongest["peak_above_floor_db"] > 10


def test_capture_path_cannot_escape_dataset(tmp_path):
    record = {
        "iq_path": "../outside.npy",
        "sample_rate_hz": 10_000_000.0,
        "center_frequency_hz": 2_450_000_000.0,
    }
    try:
        analyze_capture(record, tmp_path)
    except ValueError as error:
        assert "escapes" in str(error)
    else:
        raise AssertionError("Expected path traversal to be rejected")


def test_edge_guard_keeps_a_center_tone_ahead_of_an_edge_tone(tmp_path):
    sample_rate_hz = 10_000_000.0
    count = 131_072
    time = np.arange(count) / sample_rate_hz
    samples = (
        np.exp(2j * np.pi * 500_000.0 * time)
        + np.exp(2j * np.pi * 4_980_000.0 * time)
    ).astype(np.complex64)
    np.save(tmp_path / "capture.npy", samples)
    record = {
        "iq_path": "capture.npy",
        "sample_rate_hz": sample_rate_hz,
        "center_frequency_hz": 2_450_000_000.0,
    }

    detections = analyze_capture(record, tmp_path, frame_count=8)

    assert detections
    assert abs(detections[0]["peak_frequency_mhz"] - 2450.5) < 0.01
