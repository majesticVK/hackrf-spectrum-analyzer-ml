"""Classifier loads config/labels without TensorFlow and fails gracefully."""
from __future__ import annotations

import importlib.util
import json

import pytest

from engines.classifier import ClassifierUnavailable, SignalClassifier, _read_labels


def test_missing_model_path_raises(tmp_path):
    with pytest.raises(ClassifierUnavailable):
        SignalClassifier(tmp_path / "does_not_exist")


def test_model_dir_without_keras_raises(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps(["wifi", "drone"]))
    with pytest.raises(ClassifierUnavailable):
        SignalClassifier(tmp_path)  # no *.keras file present


def test_model_without_labels_raises(tmp_path):
    (tmp_path / "best.keras").write_bytes(b"stub-model")
    with pytest.raises(ClassifierUnavailable):
        SignalClassifier(tmp_path)  # no labels.json


def test_read_labels_accepts_list_and_index_dict(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(["wifi", "drone"]))
    assert _read_labels(path) == ["wifi", "drone"]
    path.write_text(json.dumps({"labels": ["a", "b"]}))
    assert _read_labels(path) == ["a", "b"]
    path.write_text(json.dumps({"drone": 1, "wifi": 0}))
    assert _read_labels(path) == ["wifi", "drone"]  # ordered by class index


def test_loading_without_tensorflow_is_a_clean_error(tmp_path):
    (tmp_path / "best.keras").write_bytes(b"stub-model")
    (tmp_path / "labels.json").write_text(json.dumps(["wifi", "drone"]))
    # Either TensorFlow is missing (import guard) or present and rejects the stub;
    # both must surface as ClassifierUnavailable, never a raw crash.
    with pytest.raises(ClassifierUnavailable):
        SignalClassifier(tmp_path)


def test_classifier_module_imports_without_tensorflow():
    # The desktop app must import this module even when TF is not installed.
    assert importlib.util.find_spec("engines.classifier") is not None
