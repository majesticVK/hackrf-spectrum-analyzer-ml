import numpy as np

from engines.detection_engine import SignalDetectionEngine


def _noise_spectrum(noise_floor_db: float = -100.0) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(-20.0, 21.0), np.full(41, noise_floor_db)


def test_no_signal_produces_no_candidates() -> None:
    frequencies, power_db = _noise_spectrum()

    detections = SignalDetectionEngine(detection_threshold_db=6.0).detect(frequencies, power_db)

    assert detections == []


def test_one_signal_reports_its_frequency_region_and_peak() -> None:
    frequencies, power_db = _noise_spectrum()
    power_db[(frequencies >= 4.0) & (frequencies <= 6.0)] = [-80.0, -60.0, -80.0]

    detections = SignalDetectionEngine(detection_threshold_db=10.0).detect(frequencies, power_db)

    assert len(detections) == 1
    signal = detections[0]
    assert signal.start_frequency_hz == 3.5
    assert signal.end_frequency_hz == 6.5
    assert signal.center_frequency_hz == 5.0
    assert signal.bandwidth_hz == 3.0
    assert signal.peak_power_db == -60.0


def test_multiple_separated_signals_produce_multiple_candidates() -> None:
    frequencies, power_db = _noise_spectrum()
    power_db[(frequencies >= -12.0) & (frequencies <= -10.0)] = -70.0
    power_db[(frequencies >= 10.0) & (frequencies <= 12.0)] = -65.0

    detections = SignalDetectionEngine(detection_threshold_db=10.0).detect(frequencies, power_db)

    assert len(detections) == 2
    assert [signal.center_frequency_hz for signal in detections] == [-11.0, 11.0]


def test_weak_signal_below_relative_threshold_is_rejected() -> None:
    frequencies, power_db = _noise_spectrum()
    power_db[frequencies == 0.0] = -96.0

    detections = SignalDetectionEngine(detection_threshold_db=6.0).detect(frequencies, power_db)

    assert detections == []


def test_overlapping_signals_are_one_contiguous_candidate() -> None:
    frequencies, power_db = _noise_spectrum()
    # Two energy groups overlap in bins 1 through 3, leaving no below-threshold gap.
    power_db[(frequencies >= 0.0) & (frequencies <= 4.0)] = -70.0

    detections = SignalDetectionEngine(detection_threshold_db=10.0).detect(frequencies, power_db)

    assert len(detections) == 1
    assert detections[0].bandwidth_hz == 5.0


def test_floor_tracks_changed_noise_level_and_minimum_width_rejects_spikes() -> None:
    frequencies, low_noise_power = _noise_spectrum(noise_floor_db=-100.0)
    _, high_noise_power = _noise_spectrum(noise_floor_db=-70.0)
    low_noise_power[frequencies == 5.0] = -60.0
    high_noise_power[(frequencies >= 5.0) & (frequencies <= 7.0)] = -45.0
    engine = SignalDetectionEngine(detection_threshold_db=10.0, minimum_bandwidth_hz=2.0)

    assert engine.estimate_noise_floor(low_noise_power) == -100.0
    assert engine.estimate_noise_floor(high_noise_power) == -70.0
    assert engine.detect(frequencies, low_noise_power) == []  # One 1 Hz noise-like spike is too narrow.
    assert len(engine.detect(frequencies, high_noise_power)) == 1
