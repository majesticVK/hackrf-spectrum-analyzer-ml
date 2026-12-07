"""Audit, feature-extract and organize recorded IQ for ML training.

The cleaner never edits or deletes raw captures. It emits manifests and a
review queue that point back to the original atomic NumPy recordings.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.band_taxonomy import BAND_CLASSES, band_class_index, band_metadata
from engines.dataset_storage import as_complex
from engines.iq_features import extract_features  # single source of truth (also used live)
from tools.rebuild_dataset_manifest import rebuild_manifest


FEATURE_NAMES = (
    "rms_db",
    "peak_to_rms_db",
    "dc_ratio_db",
    "clip_fraction",
    "zero_fraction",
    "iq_imbalance_db",
    "iq_correlation",
    "spectral_centroid",
    "occupied_bandwidth_99",
    "spectral_flatness",
    "spectral_entropy",
    "envelope_variation",
)

QUALITY_THRESHOLDS = {
    "severe_clipping_fraction": 0.01,
    "possible_clipping_fraction": 0.001,
    "large_dc_component_db": -6.0,
    "large_iq_imbalance_db": 6.0,
    "i_q_correlation": 0.35,
    "many_zero_samples_fraction": 0.10,
    "statistical_outlier_score": 6.0,
}


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    temporary.replace(path)


def _read_manifest(dataset_root: Path) -> list[dict[str, object]]:
    manifest = dataset_root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest does not exist: {manifest}")
    rows = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on manifest line {line_number}: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Manifest line {line_number} must contain a JSON object.")
        rows.append(row)
    return rows


# extract_features / _spectrum_features now live in engines.iq_features (numpy
# only) so the live classifier can reuse them without importing this CLI module.
# extract_features is imported at the top of this file.


def _robust_scale(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(matrix, axis=0)
    scale = 1.4826 * np.median(np.abs(matrix - median), axis=0)
    fallback = np.std(matrix, axis=0)
    scale = np.where(scale > 1e-9, scale, np.where(fallback > 1e-9, fallback, 1.0))
    return (matrix - median) / scale, median, scale


def _kmeans(matrix: np.ndarray, k: int, iterations: int = 100) -> tuple[np.ndarray, np.ndarray]:
    centers = [matrix[0]]
    for _ in range(1, k):
        nearest = np.min(np.stack([np.sum((matrix - center) ** 2, axis=1) for center in centers]), axis=0)
        centers.append(matrix[int(np.argmax(nearest))])
    centers_array = np.stack(centers).copy()
    labels = np.zeros(matrix.shape[0], dtype=int)
    for _ in range(iterations):
        distances = np.sum((matrix[:, None, :] - centers_array[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(distances, axis=1)
        new_centers = np.stack([
            np.mean(matrix[new_labels == index], axis=0) if np.any(new_labels == index) else centers_array[index]
            for index in range(k)
        ])
        if np.array_equal(labels, new_labels) and np.allclose(centers_array, new_centers):
            labels = new_labels
            centers_array = new_centers
            break
        labels, centers_array = new_labels, new_centers
    return labels, centers_array


def _silhouette(distance_matrix: np.ndarray, labels: np.ndarray) -> float:
    values = []
    for index, label in enumerate(labels):
        same = labels == label
        same[index] = False
        if not np.any(same):
            values.append(0.0)
            continue
        a = float(np.mean(distance_matrix[index, same]))
        b = min(
            (float(np.mean(distance_matrix[index, labels == other])) for other in set(labels) if other != label),
            default=a,
        )
        values.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(values))


def cluster_unlabeled(
    matrix: np.ndarray, max_clusters: int = 8, *, silhouette_sample: int = 1500, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Robust-scale, PCA-project and choose k-means groups by silhouette score.

    K-means assigns every point, but the O(n^2) silhouette score is evaluated on
    a bounded random sample so cleaning stays scalable to large datasets. For
    datasets at or below ``silhouette_sample`` the whole set is used, so small
    runs are unchanged.
    """
    count = matrix.shape[0]
    if count < 4:
        return np.zeros(count, dtype=int), np.ones(count), {"cluster_count": 1, "silhouette": None}
    scaled, median, scale = _robust_scale(matrix)
    centered = scaled - np.mean(scaled, axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    dimensions = min(6, vt.shape[0])
    embedded = centered @ vt[:dimensions].T
    if count > silhouette_sample:
        sample_index = np.sort(
            np.random.default_rng(seed).choice(count, size=silhouette_sample, replace=False)
        )
    else:
        sample_index = np.arange(count)
    sample_points = embedded[sample_index]
    pairwise = np.sqrt(
        np.maximum(np.sum((sample_points[:, None, :] - sample_points[None, :, :]) ** 2, axis=2), 0.0)
    )
    candidates = []
    minimum_cluster_size = max(2, int(np.ceil(count * 0.02)))
    for k in range(2, min(max_clusters, count - 1) + 1):
        labels, centers = _kmeans(embedded, k)
        cluster_sizes = np.bincount(labels, minlength=k)
        if len(set(labels)) != k or int(np.min(cluster_sizes)) < minimum_cluster_size:
            continue
        score = _silhouette(pairwise, labels[sample_index])
        candidates.append((score, k, labels, centers))
    if not candidates or max(item[0] for item in candidates) < 0.10:
        labels, centers, score = np.zeros(count, dtype=int), np.mean(embedded, axis=0, keepdims=True), None
    else:
        score, _, labels, centers = max(candidates, key=lambda item: item[0])
    distances = np.sqrt(np.sum((embedded[:, None, :] - centers[None, :, :]) ** 2, axis=2))
    ordered = np.sort(distances, axis=1)
    confidence = np.ones(count) if centers.shape[0] == 1 else 1.0 - ordered[:, 0] / np.maximum(ordered[:, 1], 1e-12)
    explained = singular**2 / max(float(np.sum(singular**2)), 1e-12)
    details = {
        "cluster_count": int(centers.shape[0]),
        "silhouette": None if score is None else float(score),
        "pca_dimensions": dimensions,
        "pca_explained_variance": [float(value) for value in explained[:dimensions]],
        "feature_median": dict(zip(FEATURE_NAMES, map(float, median))),
        "feature_scale": dict(zip(FEATURE_NAMES, map(float, scale))),
        "minimum_cluster_size": minimum_cluster_size,
        "silhouette_sample_size": int(sample_index.size),
    }
    return labels, confidence, details


def _file_key(path: Path) -> tuple[int, int] | None:
    """Cheap identity for cache validation: ``(size, mtime_ns)`` or None if missing."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def _load_feature_cache(path: Path, fft_size: int, segments: int) -> dict[str, dict]:
    """Load a feature cache, discarding it if the extraction parameters changed."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("fft_size") == fft_size and payload.get("segments") == segments:
            entries = payload.get("entries", {})
            if isinstance(entries, dict):
                return dict(entries)
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return {}


def _save_feature_cache(path: Path, fft_size: int, segments: int, entries: dict[str, dict]) -> None:
    payload = {"fft_size": fft_size, "segments": segments, "entries": entries}
    temporary = Path(path).with_name(Path(path).name + ".partial")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)


def _resolve_jobs(jobs: int | None) -> int:
    """Turn a ``--jobs`` value (0/None means auto) into a worker count."""
    if not jobs or jobs <= 0:
        return max(1, min(os.cpu_count() or 1, 8))
    return max(1, int(jobs))


def _featurize_capture(dataset_root: Path, source: dict, fft_size: int, segments: int) -> dict:
    """Load one capture (int8 or complex), extract features and a dedup hash."""
    relative_path = str(source.get("iq_path", ""))
    data_path = Path(dataset_root) / relative_path
    try:
        if not data_path.is_file():
            raise FileNotFoundError("IQ file is missing")
        stored = np.load(data_path, allow_pickle=False)
        samples = as_complex(stored)
        expected = int(source.get("sample_count", samples.size))
        if samples.size != expected:
            raise ValueError(f"sample count mismatch: metadata={expected}, file={samples.size}")
        features = extract_features(samples, fft_size=fft_size, segments=segments)
        # Hash the raw stored bytes (int8 is 4x smaller than complex) for dedup.
        fingerprint = hashlib.sha256(np.ascontiguousarray(stored).tobytes()).hexdigest()
        return {"features": features, "sha256": fingerprint, "error": None}
    except Exception as error:
        return {"features": None, "sha256": None, "error": str(error)}


def _featurize_all(
    dataset_root: Path,
    source_rows: list[dict],
    *,
    fft_size: int,
    segments: int,
    jobs: int,
    cache_path: Path,
) -> list[dict]:
    """Featurize every capture, reusing cached results and threading the rest."""
    dataset_root = Path(dataset_root)
    cache = _load_feature_cache(cache_path, fft_size, segments)
    total = len(source_rows)
    computed: list[dict | None] = [None] * total
    pending: list[tuple[int, dict, str, tuple[int, int] | None]] = []
    for index, source in enumerate(source_rows):
        relative_path = str(source.get("iq_path", ""))
        key = _file_key(dataset_root / relative_path)
        entry = cache.get(relative_path)
        if (
            key is not None and entry
            and entry.get("size") == key[0] and entry.get("mtime") == key[1]
            and entry.get("features") is not None and entry.get("sha256") is not None
        ):
            computed[index] = {"features": entry["features"], "sha256": entry["sha256"], "error": None}
        else:
            pending.append((index, source, relative_path, key))

    done = total - len(pending)
    if done:
        print(f"Audited {done}/{total} captures", flush=True)

    def _work(item):
        idx, source, relative_path, key = item
        return idx, relative_path, key, _featurize_capture(dataset_root, source, fft_size, segments)

    if pending:
        workers = _resolve_jobs(jobs)
        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 and len(pending) > 8 else None
        try:
            results = pool.map(_work, pending) if pool is not None else map(_work, pending)
            for idx, relative_path, key, outcome in results:
                computed[idx] = outcome
                if outcome["error"] is None and key is not None:
                    cache[relative_path] = {
                        "size": key[0], "mtime": key[1],
                        "sha256": outcome["sha256"], "features": outcome["features"],
                    }
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"Audited {done}/{total} captures", flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        _save_feature_cache(cache_path, fft_size, segments, cache)
    return [outcome if outcome is not None else {"features": None, "sha256": None, "error": "not processed"} for outcome in computed]


def clean_dataset(
    dataset_root: Path,
    output_root: Path | None = None,
    *,
    fft_size: int = 4096,
    segments: int = 8,
    max_clusters: int = 8,
    max_records: int | None = None,
    jobs: int = 0,
    run_id: str | None = None,
) -> dict[str, object]:
    dataset_root = Path(dataset_root).resolve()
    source_rows = _read_manifest(dataset_root)
    if max_records is not None:
        source_rows = source_rows[:max_records]
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(output_root or dataset_root / "cleaned") / run_id
    output_root.mkdir(parents=True, exist_ok=False)

    computed = _featurize_all(
        dataset_root, source_rows, fft_size=fft_size, segments=segments,
        jobs=jobs, cache_path=dataset_root / ".feature_cache.json",
    )

    records: list[dict[str, object]] = []
    fingerprints: dict[str, str] = {}
    feature_rows: list[list[float]] = []
    feature_record_indices: list[int] = []
    for index, source in enumerate(source_rows):
        reasons: list[str] = []
        review: list[str] = []
        relative_path = str(source.get("iq_path", ""))
        capture_band = band_metadata(
            float(source.get("center_frequency_hz", 0.0)),
            str(source.get("band_name")) if source.get("band_name") else None,
        )
        result: dict[str, object] = {
            **source,
            **capture_band,
            "source_iq_path": relative_path,
            "quality_disposition": "keep",
            "quality_reasons": reasons,
            "review_reasons": review,
            "cluster_id": None,
            "cluster_confidence": None,
            "anomaly_score": None,
            "duplicate_of": None,
        }
        outcome = computed[index]
        if outcome["error"] is not None:
            reasons.append(f"invalid_capture: {outcome['error']}")
        else:
            features = outcome["features"]
            fingerprint = outcome["sha256"]
            if fingerprint in fingerprints:
                result["duplicate_of"] = fingerprints[fingerprint]
                reasons.append("exact_duplicate")
            else:
                fingerprints[fingerprint] = relative_path
            if bool(source.get("discontinuity_before_capture", False)):
                review.append("stream_gap_before_capture")
            if features["clip_fraction"] >= QUALITY_THRESHOLDS["severe_clipping_fraction"]:
                reasons.append("severe_clipping")
            elif features["clip_fraction"] >= QUALITY_THRESHOLDS["possible_clipping_fraction"]:
                review.append("possible_clipping")
            if features["dc_ratio_db"] > QUALITY_THRESHOLDS["large_dc_component_db"]:
                review.append("large_dc_component")
            if abs(features["iq_imbalance_db"]) > QUALITY_THRESHOLDS["large_iq_imbalance_db"]:
                review.append("large_iq_imbalance")
            if abs(features["iq_correlation"]) > QUALITY_THRESHOLDS["i_q_correlation"]:
                review.append("i_q_correlation")
            if features["zero_fraction"] > QUALITY_THRESHOLDS["many_zero_samples_fraction"]:
                review.append("many_zero_samples")
            result.update(features)
            result["sha256"] = fingerprint
            feature_rows.append([features[name] for name in FEATURE_NAMES])
            feature_record_indices.append(len(records))
        if reasons:
            result["quality_disposition"] = "reject"
        records.append(result)

    if feature_rows:
        matrix = np.asarray(feature_rows, dtype=np.float64)
        scaled, _, _ = _robust_scale(matrix)
        anomaly = np.sqrt(np.mean(np.minimum(np.abs(scaled), 20.0) ** 2, axis=1))
        accepted_unlabeled = [
            row_index for row_index, record_index in enumerate(feature_record_indices)
            if str(records[record_index].get("label", "")).lower().startswith("unlabeled")
            and records[record_index]["quality_disposition"] != "reject"
        ]
        for feature_index in accepted_unlabeled:
            records[feature_record_indices[feature_index]]["review_reasons"].append("human_label_required")
        valid_unlabeled = [
            feature_index for feature_index in accepted_unlabeled
            if anomaly[feature_index] <= QUALITY_THRESHOLDS["statistical_outlier_score"]
        ]
        if valid_unlabeled:
            labels, confidence, cluster_details = cluster_unlabeled(matrix[valid_unlabeled], max_clusters)
            for position, feature_index in enumerate(valid_unlabeled):
                record = records[feature_record_indices[feature_index]]
                record["cluster_id"] = int(labels[position])
                record["cluster_confidence"] = float(confidence[position])
        else:
            cluster_details = {"cluster_count": 0, "silhouette": None}
        for feature_index, record_index in enumerate(feature_record_indices):
            records[record_index]["anomaly_score"] = float(anomaly[feature_index])
            if anomaly[feature_index] > QUALITY_THRESHOLDS["statistical_outlier_score"]:
                records[record_index]["review_reasons"].append("statistical_outlier")
    else:
        cluster_details = {"cluster_count": 0, "silhouette": None}

    accepted = [row for row in records if row["quality_disposition"] == "keep"]
    rejected = [row for row in records if row["quality_disposition"] == "reject"]
    review_queue = [row for row in accepted if row["review_reasons"]]
    _write_jsonl(output_root / "records.jsonl", records)
    _write_jsonl(output_root / "accepted_manifest.jsonl", accepted)
    _write_jsonl(output_root / "rejected_manifest.jsonl", rejected)

    bands_directory = output_root / "bands"
    bands_directory.mkdir()
    band_distribution: dict[str, int] = {}
    for band_name in [band.name for band in BAND_CLASSES] + ["Custom"]:
        band_rows = [row for row in accepted if row["band_name"] == band_name]
        band_distribution[band_name] = len(band_rows)
        if band_rows:
            slug = band_name.lower().replace(".", "_").replace(" ", "_")
            _write_jsonl(bands_directory / f"{slug}.jsonl", band_rows)
    _write_json(
        output_root / "band_classes.json",
        {
            "classes": [
                {
                    "class_id": band.class_id,
                    "name": band.name,
                    "center_frequency_hz": band.center_frequency_hz,
                    "minimum_frequency_hz": band.minimum_frequency_hz,
                    "maximum_frequency_hz": band.maximum_frequency_hz,
                }
                for band in BAND_CLASSES
            ],
            "class_index": band_class_index(),
            "custom_class_id": -1,
        },
    )
    with (output_root / "band_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["band_name", "band_class_id", "accepted_captures"])
        writer.writeheader()
        for band_name, count in band_distribution.items():
            writer.writerow({
                "band_name": band_name,
                "band_class_id": band_class_index().get(band_name, -1),
                "accepted_captures": count,
            })

    with (output_root / "features.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["source_iq_path", "label", "band_name", "band_class_id", "quality_disposition", "cluster_id", "cluster_confidence", "anomaly_score", *FEATURE_NAMES]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (output_root / "review_queue.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["source_iq_path", "current_label", "band_name", "band_class_id", "cluster_id", "cluster_confidence", "anomaly_score", "review_reasons", "human_label", "review_decision"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in review_queue:
            writer.writerow({
                "source_iq_path": row["source_iq_path"],
                "current_label": row.get("label"),
                "band_name": row.get("band_name"),
                "band_class_id": row.get("band_class_id"),
                "cluster_id": row.get("cluster_id"),
                "cluster_confidence": row.get("cluster_confidence"),
                "anomaly_score": row.get("anomaly_score"),
                "review_reasons": ";".join(row["review_reasons"]),
                "human_label": "",
                "review_decision": "",
            })

    preprocessing = {
        "raw_data_modified": False,
        "training_transform": ["center crop to model input length", "subtract complex mean (DC removal)", "divide by RMS", "stack I and Q as two float32 channels"],
        "augmentation_recommendations": ["random time crop", "random phase rotation", "small frequency shift", "SNR variation using real background captures"],
        "warning": "cluster_id is a review group, not a verified RF class label",
    }
    _write_json(output_root / "preprocessing.json", preprocessing)
    summary: dict[str, object] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "output_directory": str(output_root),
        "input_capture_count": len(source_rows),
        "accepted_capture_count": len(accepted),
        "rejected_capture_count": len(rejected),
        "review_capture_count": len(review_queue),
        "quality_review_capture_count": sum(
            any(reason != "human_label_required" for reason in row["review_reasons"])
            for row in accepted
        ),
        "human_label_required_count": sum(
            "human_label_required" in row["review_reasons"] for row in accepted
        ),
        "exact_duplicate_count": sum(row.get("duplicate_of") is not None for row in records),
        "statistical_outlier_count": sum("statistical_outlier" in row["review_reasons"] for row in records),
        "clusters": cluster_details,
        "band_distribution": band_distribution,
        "quality_thresholds": QUALITY_THRESHOLDS,
        "preprocessing": preprocessing,
    }
    _write_json(output_root / "cleaning_report.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean and organize recorded IQ without changing raw captures.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fft-size", type=int, default=4096)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--max-clusters", type=int, default=8)
    parser.add_argument("--max-records", type=int, default=None, help="Useful for a quick audit or test run")
    parser.add_argument("--jobs", type=int, default=0, help="Parallel feature-extraction workers (0 = auto)")
    parser.add_argument("--rebuild-manifest", action="store_true", help="Rescan files first, useful after folders are renamed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.rebuild_manifest:
            print(json.dumps(rebuild_manifest(args.dataset), indent=2), flush=True)
        clean_dataset(args.dataset, args.output, fft_size=args.fft_size, segments=args.segments,
                      max_clusters=args.max_clusters, max_records=args.max_records, jobs=args.jobs)
    except (OSError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
