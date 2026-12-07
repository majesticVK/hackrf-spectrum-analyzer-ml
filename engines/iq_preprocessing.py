"""Training-time preprocessing for recorded complex IQ arrays."""

from __future__ import annotations

import numpy as np

from config.band_taxonomy import BAND_CLASSES


def preprocess_iq(
    samples: np.ndarray,
    *,
    remove_dc: bool = True,
    normalize_rms: bool = True,
    target_samples: int | None = None,
) -> np.ndarray:
    """Return model-ready float32 I/Q channels with shape ``(2, samples)``.

    Raw recordings are never modified. Cropping is deterministic and centered,
    which makes repeated evaluation reproducible. Random cropping and other
    augmentation belong in the training data loader.
    """
    iq = np.asarray(samples)
    if iq.ndim == 2 and iq.shape[1] == 2 and not np.iscomplexobj(iq):
        # Accept CS8 (N, 2) int8 captures by decoding to complex first.
        iq = (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 128.0
    if iq.ndim != 1 or not np.iscomplexobj(iq):
        raise ValueError("samples must be a one-dimensional complex IQ array.")
    if iq.size == 0 or not np.all(np.isfinite(iq)):
        raise ValueError("samples must be non-empty and finite.")
    if target_samples is not None:
        if target_samples <= 0:
            raise ValueError("target_samples must be positive.")
        if iq.size < target_samples:
            raise ValueError(f"Need {target_samples:,} samples, received {iq.size:,}.")
        start = (iq.size - target_samples) // 2
        iq = iq[start : start + target_samples]
    iq = iq.astype(np.complex64, copy=True)
    if remove_dc:
        iq -= np.mean(iq, dtype=np.complex128)
    if normalize_rms:
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        if not np.isfinite(rms) or rms <= 1e-12:
            raise ValueError("Cannot normalize a zero-energy IQ array.")
        iq /= rms
    return np.stack((iq.real, iq.imag)).astype(np.float32, copy=False)


def preprocess_band_example(
    samples: np.ndarray,
    metadata: dict[str, object],
    *,
    target_samples: int | None = None,
) -> tuple[np.ndarray, int]:
    """Return model input and the stable GUI-band target class.

    Do not feed center frequency or a band one-hot vector into a model whose
    target is this band ID; that would leak the answer directly into the input.
    """
    class_id = int(metadata.get("band_class_id", -1))
    if class_id not in {band.class_id for band in BAND_CLASSES}:
        raise ValueError("Capture does not have a recognized GUI band class.")
    return preprocess_iq(samples, target_samples=target_samples), class_id
