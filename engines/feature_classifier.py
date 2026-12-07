"""Live signal-type classification from engineered spectral features.

This is a dependency-light alternative to the spectrogram CNN in
``engines/classifier.py``. It loads a JSON random-forest model produced by
``training/train_feature_classifier.py`` and classifies a live IQ window using
exactly the same feature extractor the cleaning pipeline uses
(``engines.iq_features.extract_features``, numpy only). No TensorFlow and no CLI
tools package are imported at inference time, so the desktop application can
classify without the heavy training dependencies installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from engines.iq_features import extract_features


class ClassifierUnavailable(RuntimeError):
    """Raised when a trained feature model cannot be loaded."""


@dataclass(frozen=True)
class Prediction:
    """One classification result for a live capture window.

    ``label``/``confidence`` are the fine-grained top class. ``group_label``/
    ``group_confidence`` collapse physically similar classes (e.g. Bluetooth and
    the RC drone, both 2.4 GHz frequency hoppers) into one reported category,
    which is far more reliable than telling those two apart.
    """

    label: str
    confidence: float
    probabilities: tuple[tuple[str, float], ...]
    group_label: str = ""
    group_confidence: float = 0.0
    group_detail: str = ""  # best member label when group_label is a real group


def forest_predict_proba(model: dict, features: np.ndarray) -> np.ndarray:
    """Average the per-tree leaf probabilities for each row of ``features``.

    ``features`` is (N, F) ordered to match ``model['features']``. Each tree is a
    flat list of nodes; an internal node is ``[feature, threshold, left, right]``
    and a leaf is ``[-1, class_probabilities, -1, -1]`` (probabilities in slot 1).
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[None, :]
    class_count = len(model["labels"])
    totals = np.zeros((features.shape[0], class_count), dtype=np.float64)
    trees = model["trees"]
    for tree in trees:
        for row_index in range(features.shape[0]):
            node = 0
            while True:
                feature_index, payload, left, right = tree[node]
                if feature_index < 0:
                    totals[row_index] += np.asarray(payload, dtype=np.float64)
                    break
                node = left if features[row_index, feature_index] <= payload else right
    return totals / max(1, len(trees))


class FeatureSignalClassifier:
    """Load a random-forest feature model and label live IQ windows."""

    def __init__(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        if model_path.is_dir():
            candidate = model_path / "feature_model.json"
            if not candidate.is_file():
                raise ClassifierUnavailable(f"feature_model.json not found in {model_path}.")
            model_path = candidate
        if not model_path.is_file():
            raise ClassifierUnavailable(f"Model path does not exist: {model_path}")
        try:
            model = json.loads(model_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise ClassifierUnavailable(f"Could not read feature model {model_path}: {error}") from error
        if model.get("model_type") != "random_forest":
            raise ClassifierUnavailable(f"{model_path} is not a feature random-forest model.")
        self.model = model
        self.labels: list[str] = list(model["labels"])
        self.feature_names: list[str] = list(model["features"])
        # Optional reporting groups: {group_name: [member_label, ...]}. Members
        # that are not real labels are ignored; unlisted labels stand alone.
        self.groups: dict[str, list[str]] = {}
        self._label_group: dict[str, str] = {}
        for name, members in (model.get("groups") or {}).items():
            valid = [m for m in members if m in self.labels]
            if valid:
                self.groups[str(name)] = valid
                for member in valid:
                    self._label_group[member] = str(name)
        self.fft_size = int(model.get("fft_size", 4096))
        self.segments = int(model.get("segments", 8))
        self.window_samples = int(model.get("window_samples", 131_072))
        # Rebuild each tree's leaf probabilities as numpy arrays once, so the hot
        # path adds vectors instead of Python lists.
        self._trees = [
            [
                (
                    int(node[0]),
                    np.asarray(node[1], dtype=np.float64) if int(node[0]) < 0 else float(node[1]),
                    int(node[2]),
                    int(node[3]),
                )
                for node in tree
            ]
            for tree in model["trees"]
        ]

    def _feature_vector(self, iq: np.ndarray) -> np.ndarray | None:
        try:
            values = extract_features(iq, fft_size=self.fft_size, segments=self.segments)
        except (ValueError, FloatingPointError):
            return None
        try:
            return np.asarray([float(values[name]) for name in self.feature_names], dtype=np.float64)
        except KeyError:
            return None

    def _predict_proba(self, vector: np.ndarray) -> np.ndarray:
        totals = np.zeros(len(self.labels), dtype=np.float64)
        for tree in self._trees:
            node = 0
            while True:
                feature_index, payload, left, right = tree[node]
                if feature_index < 0:
                    totals += payload
                    break
                node = left if vector[feature_index] <= payload else right
        return totals / max(1, len(self._trees))

    def predict(self, iq: np.ndarray) -> Prediction | None:
        """Return a prediction for one IQ window, or ``None`` if it is unusable."""
        iq = np.asarray(iq)
        if iq.ndim == 2 and iq.shape[1] == 2 and not np.iscomplexobj(iq):
            iq = (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 128.0
        if iq.ndim != 1 or not np.iscomplexobj(iq) or iq.size < 32:
            return None
        iq = iq.astype(np.complex64, copy=False)
        if iq.size >= self.window_samples:
            start = (iq.size - self.window_samples) // 2
            iq = iq[start : start + self.window_samples]
        vector = self._feature_vector(iq)
        if vector is None or not np.all(np.isfinite(vector)):
            return None
        probabilities = self._predict_proba(vector)
        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        group_label, group_confidence, group_detail = self._grouped_prediction(probabilities)
        return Prediction(
            label=self.labels[best] if best < len(self.labels) else str(best),
            confidence=float(probabilities[best]),
            probabilities=tuple(
                (self.labels[i] if i < len(self.labels) else str(i), float(probabilities[i]))
                for i in order
            ),
            group_label=group_label,
            group_confidence=group_confidence,
            group_detail=group_detail,
        )

    def _grouped_prediction(self, probabilities: np.ndarray) -> tuple[str, float, str]:
        """Most likely reporting category, summing probabilities within a group.

        Returns (category, summed_confidence, best_member). ``best_member`` is the
        highest-probability member label when the winning category is a real
        multi-member group, else "".
        """
        scores: dict[str, float] = {}
        members: dict[str, list[tuple[float, str]]] = {}
        for index, label in enumerate(self.labels):
            key = self._label_group.get(label, label)
            scores[key] = scores.get(key, 0.0) + float(probabilities[index])
            members.setdefault(key, []).append((float(probabilities[index]), label))
        if not scores:
            return "", 0.0, ""
        best_key, best_score = max(scores.items(), key=lambda item: item[1])
        detail = ""
        if len(self.groups.get(best_key, [])) > 1:
            detail = max(members[best_key])[1]
        return best_key, float(best_score), detail
