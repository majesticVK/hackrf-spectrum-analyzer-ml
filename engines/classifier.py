"""Optional live signal-type classification from a trained spectrogram model.

This module never imports TensorFlow at import time, so the desktop application
runs normally without it. TensorFlow is imported only when a model is actually
loaded. If it is missing, a clear ``ClassifierUnavailable`` is raised and the GUI
simply shows that no classifier is loaded.

The live spectrogram is built to match ``training/train_spectrogram_vgg.py``
exactly (complex STFT, fftshift, real+imag channels, RMS scale, resize), so a
model trained there produces meaningful predictions here.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


DEFAULT_WINDOW_SAMPLES = 131_072
DEFAULT_NFFT = 256
DEFAULT_HOP = 128
DEFAULT_IMAGE_SIZE = 128


class ClassifierUnavailable(RuntimeError):
    """Raised when a trained model cannot be loaded (missing TensorFlow/model/labels)."""


@dataclass(frozen=True)
class Prediction:
    """One classification result for a live capture window."""

    label: str
    confidence: float
    probabilities: tuple[tuple[str, float], ...]


def _read_labels(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if isinstance(payload.get("labels"), list):
            payload = payload["labels"]
        else:
            # {"class_index": {name: idx}} or a bare {name: idx} map -> order by index.
            index_map = payload.get("class_index", payload)
            payload = [name for name, _ in sorted(index_map.items(), key=lambda item: item[1])]
    if not isinstance(payload, list) or not payload:
        raise ClassifierUnavailable(f"labels.json at {path} is not a non-empty list of class names.")
    return [str(name) for name in payload]


class SignalClassifier:
    """Load a trained Keras spectrogram model and label live IQ windows."""

    def __init__(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        # Resolve model file, labels and STFT config BEFORE importing TensorFlow,
        # so a bad path or missing labels fails fast and is testable without TF.
        if model_path.is_dir():
            model_dir = model_path
            model_file = self._find_model_file(model_dir)
        else:
            if not model_path.is_file():
                raise ClassifierUnavailable(f"Model path does not exist: {model_path}")
            model_dir = model_path.parent
            model_file = model_path
        self.model_dir = model_dir
        self.model_file = model_file

        labels_path = model_dir / "labels.json"
        if not labels_path.is_file():
            raise ClassifierUnavailable(f"labels.json not found next to the model in {model_dir}.")
        self.labels = _read_labels(labels_path)

        window, nfft, hop, image = self._read_input_config(model_dir / "evaluation.json")
        self.window_samples = window
        self.nfft = nfft
        self.hop = hop
        self.image_size = image

        try:
            import tensorflow as tf
        except Exception as error:  # ImportError, or a broken TF install
            raise ClassifierUnavailable(
                "TensorFlow is not available, so live classification is disabled. "
                "Install it (pip install tensorflow) to run a trained model."
            ) from error
        self._tf = tf
        try:
            self._model = tf.keras.models.load_model(model_file, compile=False)
        except Exception as error:
            raise ClassifierUnavailable(f"Could not load the Keras model {model_file}: {error}") from error

    @staticmethod
    def _find_model_file(model_dir: Path) -> Path:
        for name in ("best.keras", "final.keras"):
            candidate = model_dir / name
            if candidate.is_file():
                return candidate
        others = sorted(model_dir.glob("*.keras"))
        if others:
            return others[0]
        raise ClassifierUnavailable(f"No .keras model file found in {model_dir}.")

    @staticmethod
    def _read_input_config(evaluation_path: Path) -> tuple[int, int, int, int]:
        window, nfft, hop, image = (
            DEFAULT_WINDOW_SAMPLES, DEFAULT_NFFT, DEFAULT_HOP, DEFAULT_IMAGE_SIZE,
        )
        if evaluation_path.is_file():
            try:
                config = json.loads(evaluation_path.read_text(encoding="utf-8")).get("input", {})
                window = int(config.get("window_samples", window))
                nfft = int(config.get("nfft", nfft))
                hop = int(config.get("hop", hop))
                image = int(config.get("image_size", image))
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        return window, nfft, hop, image

    def predict(self, iq: np.ndarray) -> Prediction | None:
        """Return a prediction for one IQ window, or ``None`` if it is unusable."""
        iq = np.asarray(iq)
        if iq.ndim == 2 and iq.shape[1] == 2 and not np.iscomplexobj(iq):
            iq = (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 128.0
        if iq.ndim != 1 or not np.iscomplexobj(iq) or iq.size < self.nfft:
            return None
        iq = iq.astype(np.complex64, copy=True)
        if iq.size >= self.window_samples:
            start = (iq.size - self.window_samples) // 2
            iq = iq[start : start + self.window_samples]
        iq = iq - iq.mean()
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        if not np.isfinite(rms) or rms <= 1e-12:
            return None
        iq = iq / rms

        image = self._spectrogram_image(iq)
        probabilities = np.asarray(self._model.predict(image, verbose=0)[0], dtype=np.float64)
        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        return Prediction(
            label=self.labels[best] if best < len(self.labels) else str(best),
            confidence=float(probabilities[best]),
            probabilities=tuple(
                (self.labels[i] if i < len(self.labels) else str(i), float(probabilities[i]))
                for i in order
            ),
        )

    def _spectrogram_image(self, iq: np.ndarray):
        """Build the (1, image, image, 1) log-magnitude spectrogram the model expects."""
        tf = self._tf
        signal = tf.convert_to_tensor(iq[None, :], dtype=tf.complex64)
        frames = tf.signal.frame(signal, frame_length=self.nfft, frame_step=self.hop)
        window = tf.cast(tf.signal.hann_window(self.nfft, dtype=tf.float32), tf.complex64)
        stft = tf.signal.fftshift(tf.signal.fft(frames * window), axes=-1)
        image = tf.math.log(tf.abs(stft) + 1e-6)[..., tf.newaxis]
        mean = tf.reduce_mean(image, axis=(1, 2, 3), keepdims=True)
        std = tf.math.reduce_std(image, axis=(1, 2, 3), keepdims=True) + 1e-6
        image = (image - mean) / std
        image = tf.image.resize(image, (self.image_size, self.image_size), antialias=True)
        return image.numpy().astype(np.float32)
