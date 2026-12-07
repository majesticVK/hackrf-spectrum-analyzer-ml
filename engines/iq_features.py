"""Engineered IQ descriptors shared by the cleaner and the live classifier.

This module depends on numpy only -- no project imports -- so live inference in
the desktop app never drags in the CLI cleaning tool's import chain. Both
``tools.clean_iq_dataset`` and ``engines.feature_classifier`` import
``extract_features`` from here, keeping a single source of truth for the exact
feature math a trained model expects.
"""

from __future__ import annotations

import numpy as np


def _spectrum_features(samples: np.ndarray, fft_size: int, segments: int) -> dict[str, float]:
    usable_fft = min(fft_size, samples.size)
    if usable_fft < 32:
        raise ValueError("At least 32 samples are required for spectral features.")
    starts = np.linspace(0, samples.size - usable_fft, min(segments, max(1, samples.size // usable_fft)), dtype=int)
    window = np.hanning(usable_fft).astype(np.float32)
    power = np.zeros(usable_fft, dtype=np.float64)
    for start in starts:
        transformed = np.fft.fftshift(np.fft.fft(samples[start : start + usable_fft] * window))
        power += np.abs(transformed) ** 2
    power /= max(1, starts.size)
    total = float(np.sum(power))
    if total <= 0:
        raise ValueError("Spectrum has zero energy.")
    probability = power / total
    offsets = np.linspace(-0.5, 0.5, usable_fft, endpoint=False)
    centroid = float(np.sum(offsets * probability))
    cdf = np.cumsum(probability)
    lower = int(np.searchsorted(cdf, 0.005))
    upper = min(int(np.searchsorted(cdf, 0.995)), usable_fft - 1)
    bandwidth = float((upper - lower + 1) / usable_fft)
    positive = np.maximum(power, np.finfo(np.float64).tiny)
    flatness = float(np.exp(np.mean(np.log(positive))) / np.mean(positive))
    entropy = float(-np.sum(probability * np.log2(np.maximum(probability, 1e-300))) / np.log2(usable_fft))
    return {
        "spectral_centroid": centroid,
        "occupied_bandwidth_99": bandwidth,
        "spectral_flatness": flatness,
        "spectral_entropy": entropy,
    }


def extract_features(samples: np.ndarray, *, fft_size: int = 4096, segments: int = 8) -> dict[str, float]:
    """Extract scale, I/Q balance, envelope and normalized spectral descriptors."""
    iq = np.asarray(samples)
    if iq.ndim != 1 or not np.iscomplexobj(iq) or iq.size < 32:
        raise ValueError("IQ data must be a one-dimensional complex array with at least 32 samples.")
    if not np.all(np.isfinite(iq)):
        raise ValueError("IQ data contains NaN or infinite values.")
    magnitude = np.abs(iq)
    rms = float(np.sqrt(np.mean(magnitude**2)))
    if rms <= 1e-12:
        raise ValueError("IQ data has zero energy.")
    mean = np.mean(iq, dtype=np.complex128)
    var_i = float(np.var(iq.real))
    var_q = float(np.var(iq.imag))
    correlation = 0.0
    if var_i > 1e-20 and var_q > 1e-20:
        correlation = float(np.corrcoef(iq.real, iq.imag)[0, 1])
    features = {
        "rms_db": float(20 * np.log10(max(rms, 1e-12))),
        "peak_to_rms_db": float(20 * np.log10(max(float(np.max(magnitude)) / rms, 1.0))),
        "dc_ratio_db": float(20 * np.log10(max(abs(mean) / rms, 1e-12))),
        "clip_fraction": float(np.mean((np.abs(iq.real) >= 127 / 128) | (np.abs(iq.imag) >= 127 / 128))),
        "zero_fraction": float(np.mean(magnitude <= 1e-12)),
        "iq_imbalance_db": float(10 * np.log10(max(var_i, 1e-20) / max(var_q, 1e-20))),
        "iq_correlation": correlation,
        "envelope_variation": float(np.std(magnitude) / max(float(np.mean(magnitude)), 1e-12)),
    }
    features.update(_spectrum_features(iq, fft_size, segments))
    return features
