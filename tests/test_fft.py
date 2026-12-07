import numpy as np
import pytest

from engines.fft_engine import FFTSpectrumEngine


def _complex_tone(sample_rate_hz: float, fft_size: int, offset_hz: float) -> np.ndarray:
    sample_numbers = np.arange(fft_size)
    return np.exp(1j * 2.0 * np.pi * offset_hz * sample_numbers / sample_rate_hz).astype(
        np.complex64
    )


def test_spectrum_has_one_value_per_fft_bin() -> None:
    engine = FFTSpectrumEngine(fft_size=256, sample_rate_hz=1_024.0)

    offsets, power_db = engine.process(np.ones(256, dtype=np.complex64))

    assert offsets.shape == (256,)
    assert power_db.shape == (256,)


def test_frequency_bins_are_evenly_spaced() -> None:
    engine = FFTSpectrumEngine(fft_size=1_024, sample_rate_hz=2_048_000.0)

    offsets, _ = engine.process(np.ones(1_024, dtype=np.complex64))

    np.testing.assert_allclose(np.diff(offsets), 2_000.0)
    assert engine.frequency_resolution_hz == 2_000.0


def test_bin_centred_tone_peaks_at_its_expected_offset() -> None:
    sample_rate_hz = 1_024.0
    engine = FFTSpectrumEngine(fft_size=1_024, sample_rate_hz=sample_rate_hz, window="hann")
    samples = _complex_tone(sample_rate_hz, 1_024, offset_hz=128.0)

    offsets, power_db = engine.process(samples)

    assert offsets[np.argmax(power_db)] == 128.0
    assert power_db.max() == pytest.approx(0.0, abs=1e-6)


def test_fftshift_places_negative_tones_on_negative_axis_side() -> None:
    engine = FFTSpectrumEngine(fft_size=1_024, sample_rate_hz=1_024.0, window="rectangular")
    samples = _complex_tone(1_024.0, 1_024, offset_hz=-128.0)

    offsets, power_db = engine.process(samples)

    assert offsets[0] == -512.0
    assert offsets[np.argmax(power_db)] == -128.0


def test_invalid_real_or_wrong_length_input_is_rejected() -> None:
    engine = FFTSpectrumEngine(fft_size=8, sample_rate_hz=8.0)

    with pytest.raises(ValueError, match="complex"):
        engine.process(np.ones(8))
    with pytest.raises(ValueError, match="exactly 8"):
        engine.process(np.ones(7, dtype=np.complex64))


def test_running_average_matches_recent_linear_power_and_resets() -> None:
    engine = FFTSpectrumEngine(fft_size=64, sample_rate_hz=64.0, average_frames=3)
    reference = FFTSpectrumEngine(fft_size=64, sample_rate_hz=64.0, average_frames=1)
    rng = np.random.default_rng(42)
    recent = []
    for _ in range(5):
        samples = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex64)
        _, single_db = reference.process(samples)
        recent.append(10 ** (single_db / 10))
        recent = recent[-3:]
        _, average_db = engine.process(samples)
        np.testing.assert_allclose(10 ** (average_db / 10), np.mean(recent, axis=0), rtol=1e-10)

    engine.reset_averaging()
    samples = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex64)
    _, after_reset = engine.process(samples)
    _, single_db = reference.process(samples)
    np.testing.assert_allclose(after_reset, single_db, atol=1e-10)
