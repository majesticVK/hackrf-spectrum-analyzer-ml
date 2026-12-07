from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engines.iq_preprocessing import preprocess_iq
from tools.clean_iq_dataset import clean_dataset, extract_features


def _make_dataset(root: Path) -> None:
    capture_dir = root / "captures/train/unlabeled/session"
    capture_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    rows = []
    saved: list[np.ndarray] = []
    for index in range(7):
        n = np.arange(256)
        if index < 3:
            samples = (0.2 * np.exp(2j * np.pi * (8 + index) * n / 256)).astype(np.complex64)
        else:
            samples = (0.03 * (rng.normal(size=256) + 1j * rng.normal(size=256))).astype(np.complex64)
        if index == 6:
            samples = saved[0].copy()
        saved.append(samples)
        path = capture_dir / f"iq_{index:06d}.npy"
        np.save(path, samples, allow_pickle=False)
        rows.append({
            "iq_path": path.relative_to(root).as_posix(),
            "metadata_path": "unused.json",
            "label": "unlabeled",
            "sample_count": 256,
            "sample_rate_hz": 1e6,
            "center_frequency_hz": 915e6,
            "session_id": "session",
            "capture_id": f"{index:06d}",
            "discontinuity_before_capture": False,
        })
    (root / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_cleaning_pipeline_keeps_raw_and_builds_review_artifacts(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _make_dataset(dataset)
    original = (dataset / "captures/train/unlabeled/session/iq_000000.npy").read_bytes()
    summary = clean_dataset(dataset, fft_size=64, segments=2, max_clusters=3, run_id="test")
    output = dataset / "cleaned/test"

    assert summary["input_capture_count"] == 7
    assert summary["exact_duplicate_count"] == 1
    assert summary["accepted_capture_count"] == 6
    assert (output / "cleaning_report.json").is_file()
    assert (output / "accepted_manifest.jsonl").is_file()
    assert (output / "review_queue.csv").is_file()
    assert (output / "bands/915_mhz.jsonl").is_file()
    assert summary["band_distribution"]["915 MHz"] == 6
    assert (dataset / "captures/train/unlabeled/session/iq_000000.npy").read_bytes() == original
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    assert sum(row["quality_disposition"] == "reject" for row in records) == 1
    assert {row["band_name"] for row in records} == {"915 MHz"}
    assert {row["band_class_id"] for row in records} == {2}
    assert all(
        row["cluster_id"] is not None
        for row in records
        if row["quality_disposition"] == "keep" and "statistical_outlier" not in row["review_reasons"]
    )


def test_model_preprocessing_removes_dc_and_normalizes_rms() -> None:
    n = np.arange(128)
    samples = (0.7 + 0.2j + 0.05 * np.exp(2j * np.pi * 7 * n / 128)).astype(np.complex64)
    channels = preprocess_iq(samples, target_samples=64)
    restored = channels[0] + 1j * channels[1]
    assert channels.shape == (2, 64)
    assert channels.dtype == np.float32
    assert abs(np.mean(restored)) < 1e-5
    assert np.sqrt(np.mean(np.abs(restored) ** 2)) == pytest.approx(1.0, rel=1e-5)


def test_feature_extraction_rejects_nonfinite_iq() -> None:
    samples = np.ones(64, dtype=np.complex64)
    samples[4] = np.nan + 1j
    with pytest.raises(ValueError, match="NaN"):
        extract_features(samples, fft_size=32, segments=1)


def test_feature_cache_is_written_reused_and_invalidated(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _make_dataset(dataset)
    clean_dataset(dataset, fft_size=64, segments=2, max_clusters=3, run_id="first")
    cache = dataset / ".feature_cache.json"
    assert cache.is_file()
    payload = json.loads(cache.read_text())
    assert payload["fft_size"] == 64 and payload["segments"] == 2
    assert len(payload["entries"]) == 7  # every capture cached

    # Second run with the same params reuses the cache and stays consistent.
    again = clean_dataset(dataset, fft_size=64, segments=2, max_clusters=3, run_id="second")
    assert again["accepted_capture_count"] == 6 and again["exact_duplicate_count"] == 1

    # Changing an extraction parameter invalidates the cache.
    clean_dataset(dataset, fft_size=32, segments=2, max_clusters=3, run_id="third")
    assert json.loads(cache.read_text())["fft_size"] == 32


def _make_int8_dataset(root: Path, count: int) -> None:
    from engines.data_source import IQFrame
    from engines.dataset_storage import IQDatasetSessionWriter

    writer = IQDatasetSessionWriter(
        root, label="wifi", center_frequency_hz=2.45e9, requested_sample_rate_hz=10e6,
        lna_gain_db=24, vga_gain_db=16, amp_enabled=False, samples_per_capture=256,
        minimum_free_gb=0, split="train", session_id="s",
    )
    rng = np.random.default_rng(1)
    for c in range(count):
        n = np.arange(256)
        samples = (
            0.2 * np.exp(2j * np.pi * (8 + c % 20) * n / 256)
            + 0.02 * (rng.standard_normal(256) + 1j * rng.standard_normal(256))
        ).astype(np.complex64)
        writer.write_frame(IQFrame(samples, 10e6, 2.45e9, c * 256, False))
    writer.close()


def test_parallel_cleaning_matches_serial_on_int8(tmp_path: Path) -> None:
    # Two identical int8 datasets (fresh caches) -> serial vs threaded must agree.
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    _make_int8_dataset(d1, 20)
    _make_int8_dataset(d2, 20)
    serial = clean_dataset(d1, fft_size=64, segments=2, jobs=1, run_id="r")
    parallel = clean_dataset(d2, fft_size=64, segments=2, jobs=4, run_id="r")  # >8 rows -> uses the pool
    assert serial["accepted_capture_count"] == parallel["accepted_capture_count"] == 20
    assert serial["exact_duplicate_count"] == parallel["exact_duplicate_count"]
    r1 = [json.loads(x) for x in (d1 / "cleaned/r/records.jsonl").read_text().splitlines()]
    r2 = [json.loads(x) for x in (d2 / "cleaned/r/records.jsonl").read_text().splitlines()]
    assert [row.get("sha256") for row in r1] == [row.get("sha256") for row in r2]


def test_cluster_unlabeled_bounds_silhouette_but_labels_all_points() -> None:
    from tools.clean_iq_dataset import cluster_unlabeled

    rng = np.random.default_rng(0)
    matrix = np.vstack([rng.normal(0.0, 0.3, size=(200, 12)), rng.normal(5.0, 0.3, size=(200, 12))])
    labels, confidence, details = cluster_unlabeled(matrix, max_clusters=4, silhouette_sample=50)
    assert labels.shape == (400,) and confidence.shape == (400,)  # every point assigned
    assert details["silhouette_sample_size"] == 50  # O(n^2) work stayed bounded
    assert details["cluster_count"] >= 2  # the two separated blobs were found
