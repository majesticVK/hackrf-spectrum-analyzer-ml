from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.rebuild_dataset_manifest import rebuild_manifest


def test_rebuild_manifest_uses_actual_renamed_paths_and_keeps_backup(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    session_dir = dataset / "captures/train/unlabeled/5.2GHZ"
    session_dir.mkdir(parents=True)
    session = {
        "session_id": "original_session_id",
        "split": "train",
        "label": "unlabeled",
        "label_slug": "unlabeled",
        "center_frequency_hz": 5.2e9,
        "band_name": "5.2 GHz",
    }
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    samples = np.ones(64, dtype=np.complex64)
    np.save(session_dir / "iq_000000.npy", samples, allow_pickle=False)
    (session_dir / "iq_000000.json").write_text(
        json.dumps({"capture_id": "000000", "sample_count": 64, "center_frequency_hz": 5.2e9}),
        encoding="utf-8",
    )
    dataset.mkdir(exist_ok=True)
    (dataset / "manifest.jsonl").write_text('{"iq_path":"old/missing.npy"}\n', encoding="utf-8")

    report = rebuild_manifest(dataset)
    row = json.loads((dataset / "manifest.jsonl").read_text())
    assert report["capture_count"] == 1
    assert report["band_counts"] == {"5.2 GHz": 1}
    assert row["iq_path"] == "captures/train/unlabeled/5.2GHZ/iq_000000.npy"
    assert row["session_id"] == "original_session_id"
    assert row["band_class_id"] == 5
    assert Path(str(report["backup"])).is_file()

