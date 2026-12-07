"""Rebuild manifest.jsonl from the files that actually exist on disk."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.band_taxonomy import band_metadata


def rebuild_manifest(dataset_root: Path, *, keep_backup: bool = True) -> dict[str, object]:
    dataset_root = Path(dataset_root).resolve()
    captures_root = dataset_root / "captures"
    if not captures_root.is_dir():
        raise FileNotFoundError(f"Capture directory does not exist: {captures_root}")

    rows: list[dict[str, object]] = []
    sessions = 0
    missing_metadata: list[str] = []
    for session_path in sorted(captures_root.rglob("session.json")):
        session = json.loads(session_path.read_text(encoding="utf-8"))
        session_directory = session_path.parent
        sessions += 1
        for iq_path in sorted(session_directory.glob("iq_*.npy")):
            metadata_path = iq_path.with_suffix(".json")
            if not metadata_path.is_file():
                missing_metadata.append(str(iq_path.relative_to(dataset_root)))
                continue
            capture = json.loads(metadata_path.read_text(encoding="utf-8"))
            center_hz = float(capture.get("center_frequency_hz", session["center_frequency_hz"]))
            capture.update({
                "iq_path": iq_path.relative_to(dataset_root).as_posix(),
                "metadata_path": metadata_path.relative_to(dataset_root).as_posix(),
                "session_id": str(session["session_id"]),
                "label": str(session["label"]),
                "label_slug": str(session.get("label_slug", session["label"])),
                "split": str(session["split"]),
                **band_metadata(center_hz, session.get("band_name")),
            })
            rows.append(capture)

    if missing_metadata:
        raise ValueError(
            f"Found {len(missing_metadata)} IQ arrays without metadata; first: {missing_metadata[0]}"
        )
    if not rows:
        raise ValueError("No complete IQ capture pairs were found.")

    manifest = dataset_root / "manifest.jsonl"
    backup = None
    if manifest.exists() and keep_backup:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = dataset_root / f"manifest.backup.{stamp}.jsonl"
        shutil.copy2(manifest, backup)
    temporary = manifest.with_name(manifest.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, manifest)

    band_counts: dict[str, int] = {}
    for row in rows:
        name = str(row["band_name"])
        band_counts[name] = band_counts.get(name, 0) + 1
    return {
        "dataset_root": str(dataset_root),
        "session_count": sessions,
        "capture_count": len(rows),
        "band_counts": dict(sorted(band_counts.items())),
        "manifest": str(manifest),
        "backup": None if backup is None else str(backup),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the IQ manifest after files are moved or renamed.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = rebuild_manifest(args.dataset, keep_backup=not args.no_backup)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

