import numpy as np
import pytest

from engines.measurement_engine import MeasurementEngine


def _synthetic_spectrum() -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.arange(-50.0, 51.0, 1.0)
    power_db = np.full(frequencies.size, -100.0)
    # A three-bin signal centred at +10 Hz with a -20 dB peak.
    power_db[(frequencies >= 9.0) & (frequencies <= 11.0)] = [-30.0, -20.0, -30.0]
    return frequencies, power_db


def test_peak_noise_floor_snr_and_span_are_measured() -> None:
    frequencies, power_db = _synthetic_spectrum()
    measurements = MeasurementEngine().measure(frequencies, power_db)

    assert measurements.peak_frequency_hz == 10.0
    assert measurements.peak_power_db == -20.0
    assert measurements.noise_floor_db == -100.0
    assert measurements.snr_db == 80.0
    assert measurements.frequency_span_hz == 100.0


def test_occupied_bandwidth_covers_known_three_bin_signal() -> None:
    frequencies, power_db = _synthetic_spectrum()

    measurements = MeasurementEngine(occupied_power_percent=0.99).measure(frequencies, power_db)

    assert measurements.occupied_bandwidth_hz == 3.0


def test_channel_power_sums_selected_linear_bin_powers() -> None:
    frequencies, power_db = _synthetic_spectrum()

    measurements = MeasurementEngine().measure(frequencies, power_db, channel_region_hz=(9.0, 11.0))

    expected_linear_power = 10.0 ** (-30.0 / 10.0) + 10.0 ** (-20.0 / 10.0) + 10.0 ** (-30.0 / 10.0)
    assert measurements.channel_power_db == pytest.approx(10.0 * np.log10(expected_linear_power))


def test_flat_noise_has_no_detected_signal_measurements() -> None:
    frequencies = np.arange(-10.0, 11.0)
    power_db = np.full(frequencies.size, -90.0)

    measurements = MeasurementEngine().measure(frequencies, power_db)

    assert not measurements.signal_detected
    assert measurements.snr_db is None
    assert measurements.occupied_bandwidth_hz is None
