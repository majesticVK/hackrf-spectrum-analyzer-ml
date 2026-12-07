from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from tools.package_colab_dataset import REQUIRED_CODE, make_package
from training.manifest import write_jsonl


def _fixture(tmp_path: Path, labels: tuple[str, ...]) -> Path:
    for relative in REQUIRED_CODE:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# training code\n", encoding="utf-8")
    rows = []
    for class_id, label in enumerate(labels):
        for split in ("train", "validation", "test"):
            for index in range(2):
                relative = f"captures/{label}/{split}/iq_{index:06d}.npy"
                path = tmp_path / "dataset" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.ones(8, dtype=np.complex64))
                rows.append({
                    "source_iq_path": relative,
                    "class_id": class_id,
                    "label": label,
                    "training_split": split,
                    "session_id": f"{label}_{split}",
                })
    manifest = tmp_path / "dataset" / "training" / "source" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    write_jsonl(manifest, rows)
    return manifest


def test_colab_package_keeps_balanced_session_splits(tmp_path: Path) -> None:
    manifest = _fixture(tmp_path, ("1.2 GHz", "2.4 GHz"))
    archive_path = tmp_path / "upload.zip"
    report = make_package(tmp_path, manifest, archive_path, samples_per_class_split=1)
    assert report["capture_count"] == 6
    assert report["session_count"] == 6
    with zipfile.ZipFile(archive_path) as archive:
        name = report["training_manifest_inside_archive"]
        rows = [json.loads(line) for line in archive.read(name).splitlines()]
        assert len(rows) == 6
        assert len({row["session_id"] for row in rows}) == 6
        assert all(f"dataset/{row['source_iq_path']}" in archive.namelist() for row in rows)


def test_colab_package_refuses_915_mhz(tmp_path: Path) -> None:
    manifest = _fixture(tmp_path, ("1.2 GHz", "915 MHz"))
    with pytest.raises(ValueError, match="exclude 915 MHz"):
        make_package(tmp_path, manifest, tmp_path / "upload.zip", samples_per_class_split=1)
