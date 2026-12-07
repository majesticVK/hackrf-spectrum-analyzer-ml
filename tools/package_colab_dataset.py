"""Bundle a balanced, session-safe IQ pilot dataset for Google Colab."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.train_spectrogram_vgg import balanced_limit, load_training_records


REQUIRED_CODE = (
    "training/__init__.py",
    "training/manifest.py",
    "training/train_spectrogram_vgg.py",
)


def make_package(
    project_root: Path,
    source_manifest: Path,
    archive_path: Path,
    *,
    samples_per_class_split: int = 100,
    seed: int = 2026,
) -> dict[str, object]:
    if samples_per_class_split < 1:
        raise ValueError("samples_per_class_split must be positive")
    project_root = project_root.resolve()
    source_manifest = source_manifest.resolve()
    archive_path = archive_path.resolve()
    rows, labels = load_training_records(source_manifest)
    if "915 MHz" in labels:
        raise ValueError("This Colab package must exclude 915 MHz.")
    selected = balanced_limit(rows, samples_per_class_split, seed)
    counts = Counter((str(row["training_split"]), str(row["label"])) for row in selected)
    if set(counts.values()) != {samples_per_class_split}:
        raise ValueError(
            "Some class/split groups contain fewer than "
            f"{samples_per_class_split} captures."
        )

    dataset_root = project_root / "dataset"
    relative_iq_paths = sorted({
        str(row.get("source_iq_path") or row.get("iq_path") or "").replace("\\", "/")
        for row in selected
    })
    if any(not path or path.startswith("/") or ".." in Path(path).parts for path in relative_iq_paths):
        raise ValueError("The manifest contains an invalid relative IQ path.")
    if len(relative_iq_paths) != len(selected):
        raise ValueError("The selected manifest refers to duplicate IQ paths.")
    source_files = [(dataset_root / path, f"dataset/{path}") for path in relative_iq_paths]
    source_files += [(project_root / path, path) for path in REQUIRED_CODE]
    missing = [str(path) for path, _ in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} package files; first: {missing[0]}")

    package_name = f"colab_band4_{samples_per_class_split}_seed{seed}"
    manifest_name = f"dataset/training/{package_name}/manifest.jsonl"
    labels_name = f"dataset/training/{package_name}/labels.json"
    report_name = f"dataset/training/{package_name}/report.json"
    report: dict[str, object] = {
        "source_manifest": str(source_manifest),
        "archive": str(archive_path),
        "capture_count": len(selected),
        "class_labels": labels,
        "samples_per_class_and_split": samples_per_class_split,
        "captures_by_split_and_class": {
            f"{split}/{label}": count for (split, label), count in sorted(counts.items())
        },
        "session_count": len({str(row["session_id"]) for row in selected}),
        "seed": seed,
        "training_manifest_inside_archive": manifest_name,
        "original_sessions_preserved": True,
    }
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    partial = archive_path.with_name(archive_path.name + ".partial")
    if archive_path.exists() or partial.exists():
        raise FileExistsError(f"Output already exists: {archive_path} or {partial}")

    # Store IQ without recompression. This avoids hours of CPU work on nearly
    # incompressible radio data and keeps one easy-to-upload file.
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for index, (source, archive_name) in enumerate(source_files, 1):
                archive.write(source, archive_name)
                if index % 200 == 0 or index == len(source_files):
                    print(f"Packed {index}/{len(source_files)} files", flush=True)
            manifest_lines = "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in selected
            )
            archive.writestr(manifest_name, manifest_lines)
            archive.writestr(labels_name, json.dumps({"labels": labels}, indent=2) + "\n")
            archive.writestr(report_name, json.dumps(report, indent=2, sort_keys=True) + "\n")
        partial.replace(archive_path)
    except Exception:
        # Keep a partial archive for diagnosis. The next run refuses to
        # overwrite it, preventing accidental loss of previous work.
        raise

    report["archive_bytes"] = archive_path.stat().st_size
    report["archive_gibibytes"] = round(archive_path.stat().st_size / 1024**3, 3)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class-split", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        report = make_package(
            args.project_root,
            args.manifest,
            args.output,
            samples_per_class_split=args.per_class_split,
            seed=args.seed,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
