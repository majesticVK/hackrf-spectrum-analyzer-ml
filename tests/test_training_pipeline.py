from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.manifest import prepare_training_manifest, write_jsonl
from training.train_spectrogram_vgg import balanced_limit, load_training_records


def _rows(labels=("noise", "drone"), sessions_per_class=3):
    rows = []
    for label in labels:
        for session_index in range(sessions_per_class):
            session = f"{label}_{session_index}"
            for capture in range(2):
                rows.append({
                    "session_id": session,
                    "label": label,
                    "band_name": "2.4 GHz",
                    "source_iq_path": f"captures/{session}/iq_{capture:06d}.npy",
                    "quality_disposition": "keep",
                })
    return rows


def test_training_manifest_splits_whole_sessions_and_all_classes(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    write_jsonl(source, _rows())
    report = prepare_training_manifest(
        source, tmp_path / "training", seed=7, minimum_captures_per_session=2
    )
    rows, labels = load_training_records(tmp_path / "training/manifest.jsonl")

    assert report["class_count"] == 2
    assert labels == ["drone", "noise"]
    assignments = {}
    for row in rows:
        assignments.setdefault(row["session_id"], set()).add(row["training_split"])
    assert all(len(splits) == 1 for splits in assignments.values())
    assert {row["training_split"] for row in rows} == {"train", "validation", "test"}


def test_band_task_uses_band_name_as_target(tmp_path: Path) -> None:
    rows = _rows(("ignored_a", "ignored_b"), sessions_per_class=3)
    for index, row in enumerate(rows):
        row["band_name"] = "915 MHz" if index < 6 else "5.2 GHz"
        row["label"] = "unlabeled"
    source = tmp_path / "accepted.jsonl"
    write_jsonl(source, rows)
    report = prepare_training_manifest(
        source, tmp_path / "training", task="band", minimum_captures_per_session=2
    )
    assert report["task"] == "band"
    assert report["class_index"] == {"5.2 GHz": 0, "915 MHz": 1}


def test_training_manifest_rejects_unlabeled_or_single_session_classes(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    rows = _rows(("unlabeled", "drone"), sessions_per_class=3)
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match="no verified"):
        prepare_training_manifest(source, tmp_path / "one", minimum_captures_per_session=2)

    write_jsonl(source, _rows(("noise", "drone"), sessions_per_class=1))
    with pytest.raises(ValueError, match="at least 3"):
        prepare_training_manifest(source, tmp_path / "two", minimum_captures_per_session=2)


def test_training_manifest_does_not_count_tiny_sessions(tmp_path: Path) -> None:
    rows = _rows(("noise", "drone"), sessions_per_class=3)
    rows.append({
        "session_id": "noise_tiny",
        "label": "noise",
        "band_name": "2.4 GHz",
        "source_iq_path": "captures/noise_tiny/iq_000000.npy",
        "quality_disposition": "keep",
    })
    source = tmp_path / "accepted.jsonl"
    write_jsonl(source, rows)
    report = prepare_training_manifest(
        source, tmp_path / "training", minimum_captures_per_session=2
    )
    assert report["excluded_small_sessions"] == {"noise_tiny": 1}
    prepared = [
        json.loads(line)
        for line in (tmp_path / "training/manifest.jsonl").read_text().splitlines()
    ]
    assert {row["session_id"] for row in prepared}.isdisjoint({"noise_tiny"})


def test_training_manifest_can_exclude_a_class(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    write_jsonl(source, _rows(("noise", "drone", "915 MHz"), sessions_per_class=3))
    report = prepare_training_manifest(
        source,
        tmp_path / "training",
        minimum_captures_per_session=2,
        excluded_labels={"915 MHz"},
    )
    assert report["excluded_labels"] == ["915 MHz"]
    assert report["class_index"] == {"drone": 0, "noise": 1}
    prepared = [
        json.loads(line)
        for line in (tmp_path / "training/manifest.jsonl").read_text().splitlines()
    ]
    assert {row["label"] for row in prepared} == {"drone", "noise"}


def test_balanced_limit_caps_each_class_and_split() -> None:
    rows = [
        {"training_split": split, "class_id": class_id, "value": index}
        for split in ("train", "validation", "test")
        for class_id in (0, 1)
        for index in range(10)
    ]
    selected = balanced_limit(rows, 3, seed=9)
    counts = {}
    for row in selected:
        key = (row["training_split"], row["class_id"])
        counts[key] = counts.get(key, 0) + 1
    assert set(counts.values()) == {3}
    assert len(selected) == 18
