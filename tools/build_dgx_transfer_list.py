"""Build a manifest-driven file list for training on a remote DGX system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.manifest import read_jsonl


REQUIRED_PROJECT_FILES = (
    "requirements-training.txt",
    "training/__init__.py",
    "training/manifest.py",
    "training/train_spectrogram_vgg.py",
)


def relative_to_project(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def build_transfer_list(
    project_root: Path,
    manifest: Path,
    output: Path,
    *,
    include_metadata: bool = True,
) -> dict[str, object]:
    project_root = project_root.resolve()
    manifest = manifest.resolve()
    records = read_jsonl(manifest)
    selected: set[str] = set(REQUIRED_PROJECT_FILES)

    for artifact in manifest.parent.iterdir():
        if artifact.is_file():
            selected.add(relative_to_project(artifact, project_root))

    for row in records:
        iq_relative = str(row.get("source_iq_path") or row.get("iq_path") or "").replace("\\", "/")
        if not iq_relative:
            raise ValueError("A training record has no source_iq_path or iq_path.")
        selected.add(iq_relative)
        if include_metadata:
            iq_path = project_root / "dataset" / iq_relative
            metadata_path = iq_path.with_suffix(".json")
            session_path = iq_path.parent / "session.json"
            selected.add(relative_to_project(metadata_path, project_root))
            selected.add(relative_to_project(session_path, project_root))

    # Dataset paths in manifests are relative to dataset/, while transfer entries
    # must be relative to the project root.
    normalized = {
        path if not path.startswith("captures/") else f"dataset/{path}"
        for path in selected
    }
    missing = [path for path in sorted(normalized) if not (project_root / path).is_file()]
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} transfer files are missing: {preview}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(sorted(normalized)) + "\n", encoding="utf-8")
    total_bytes = sum((project_root / path).stat().st_size for path in normalized)
    return {
        "manifest": str(manifest),
        "output": str(output.resolve()),
        "capture_count": len(records),
        "file_count": len(normalized),
        "bytes": total_bytes,
        "gibibytes": round(total_bytes / 1024**3, 3),
        "includes_metadata": include_metadata,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iq-only", action="store_true", help="Omit capture and session JSON sidecars.")
    args = parser.parse_args(argv)
    output = args.output or args.manifest.parent / "transfer_files.txt"
    try:
        report = build_transfer_list(
            args.project_root,
            args.manifest,
            output,
            include_metadata=not args.iq_only,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
