"""Apply verified session labels and create leakage-safe supervised splits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.manifest import (
    build_session_label_template,
    prepare_training_manifest,
    read_jsonl,
    read_label_overrides,
)


def latest_accepted_manifest(dataset_root: Path) -> Path:
    manifests = sorted((dataset_root / "cleaned").glob("*/accepted_manifest.jsonl"))
    if not manifests:
        raise FileNotFoundError("Run CLEAN DATA before preparing a training manifest.")
    return manifests[-1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare verified session-level RF training splits.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--session-labels", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--minimum-sessions-per-class", type=int, default=3)
    parser.add_argument(
        "--minimum-captures-per-session",
        type=int,
        default=100,
        help="Ignore short test sessions with fewer accepted captures (default: 100).",
    )
    parser.add_argument("--task", choices=["signal", "band"], default="signal")
    parser.add_argument(
        "--exclude-label",
        action="append",
        default=[],
        help="Exclude a class label from the prepared dataset; may be repeated.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = args.dataset.resolve()
    try:
        manifest = (args.manifest or latest_accepted_manifest(dataset)).resolve()
        labels_path = (args.session_labels or dataset / "session_labels.json").resolve()
        if args.task == "signal" and not labels_path.exists():
            template = build_session_label_template(read_jsonl(manifest))
            labels_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
            print(f"Created label template: {labels_path}")
            print("Fill every session label with verified ground truth, then run this command again.")
            return 2
        output = args.output or dataset / "training" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        overrides = read_label_overrides(labels_path) if args.task == "signal" else None
        report = prepare_training_manifest(
            manifest,
            output,
            label_overrides=overrides,
            seed=args.seed,
            minimum_sessions_per_class=args.minimum_sessions_per_class,
            minimum_captures_per_session=args.minimum_captures_per_session,
            excluded_labels=set(args.exclude_label),
            task=args.task,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
