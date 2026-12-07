"""Tests for the numpy feature random-forest classifier and its reporting groups."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engines.feature_classifier import (
    ClassifierUnavailable,
    FeatureSignalClassifier,
    forest_predict_proba,
)


def _write_model(directory: Path, *, groups: dict | None = None, probs=(0.2, 0.5, 0.3)) -> Path:
    """A minimal single-leaf forest that returns fixed probabilities for any input."""
    model = {
        "model_type": "random_forest",
        "labels": ["a", "b", "c"],
        "features": ["rms_db"],
        "trees": [[[-1, list(probs), -1, -1]]],  # one leaf node
        "fft_size": 256,
        "segments": 2,
        "window_samples": 4096,
        "groups": groups or {},
    }
    path = directory / "feature_model.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    return directory


def _iq(size: int = 4096) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(np.complex64)


def test_predict_returns_fine_and_group_fields(tmp_path):
    directory = _write_model(tmp_path, groups={"bc": ["b", "c"]})
    clf = FeatureSignalClassifier(directory)
    prediction = clf.predict(_iq())
    assert prediction is not None
    # Fine top-1 is "b" (0.5); the group "bc" sums to 0.8 and wins the category.
    assert prediction.label == "b"
    assert prediction.group_label == "bc"
    assert prediction.group_confidence == pytest.approx(0.8)
    assert prediction.group_detail == "b"  # highest-probability member


def test_ungrouped_model_reports_label_as_its_own_group(tmp_path):
    directory = _write_model(tmp_path, groups={})
    clf = FeatureSignalClassifier(directory)
    prediction = clf.predict(_iq())
    # With no groups, the winning category equals the fine label -> GUI shows fine.
    assert prediction.label == "b"
    assert prediction.group_label == "b"
    assert prediction.group_detail == ""


def test_groups_ignore_unknown_members(tmp_path):
    directory = _write_model(tmp_path, groups={"bc": ["b", "c", "ghost"]})
    clf = FeatureSignalClassifier(directory)
    assert clf.groups == {"bc": ["b", "c"]}


def test_forest_predict_proba_matches_leaf(tmp_path):
    directory = _write_model(tmp_path, probs=(0.1, 0.7, 0.2))
    clf = FeatureSignalClassifier(directory)
    proba = forest_predict_proba(clf.model, np.zeros((1, 1)))
    assert proba.shape == (1, 3)
    assert proba[0].tolist() == pytest.approx([0.1, 0.7, 0.2])


def test_missing_and_wrong_model_raise(tmp_path):
    with pytest.raises(ClassifierUnavailable):
        FeatureSignalClassifier(tmp_path / "does_not_exist")
    bad = tmp_path / "feature_model.json"
    bad.write_text(json.dumps({"model_type": "keras"}), encoding="utf-8")
    with pytest.raises(ClassifierUnavailable):
        FeatureSignalClassifier(tmp_path)


def test_short_iq_returns_none(tmp_path):
    directory = _write_model(tmp_path)
    clf = FeatureSignalClassifier(directory)
    assert clf.predict(np.ones(4, dtype=np.complex64)) is None
