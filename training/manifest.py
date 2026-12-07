"""Create leakage-safe supervised manifests from cleaned recording sessions."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Iterable


UNVERIFIED_LABELS = {"", "unlabeled", "unlabelled", "unlabeled_test", "unknown", "todo"}


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Line {line_number} in {path} is not a JSON object.")
        rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    temporary.replace(path)


def is_verified_label(value: object) -> bool:
    return str(value or "").strip().lower() not in UNVERIFIED_LABELS


def build_session_label_template(rows: list[dict[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["session_id"])].append(row)
    sessions = {}
    for session_id, session_rows in sorted(grouped.items()):
        labels = sorted({str(row.get("label", "")) for row in session_rows})
        bands = sorted({str(row.get("band_name", "Custom")) for row in session_rows})
        sessions[session_id] = {
            "label": labels[0] if len(labels) == 1 and is_verified_label(labels[0]) else "",
            "current_label": labels[0] if len(labels) == 1 else labels,
            "band_name": bands[0] if len(bands) == 1 else bands,
            "capture_count": len(session_rows),
            "notes": "",
        }
    return {
        "instructions": (
            "Set label to verified ground truth for every session. Use signal classes such as "
            "background_noise, wifi, drone_remote, or a specific device family. Never infer a "
            "label only from an unsupervised cluster ID."
        ),
        "sessions": sessions,
    }


def read_label_overrides(path: Path) -> dict[str, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sessions = payload.get("sessions", payload)
    if not isinstance(sessions, dict):
        raise ValueError("Session-label file must contain a sessions object.")
    overrides = {}
    for session_id, value in sessions.items():
        label = value.get("label", "") if isinstance(value, dict) else value
        overrides[str(session_id)] = str(label).strip()
    return overrides


def _session_splits(session_ids: list[str], seed: int) -> dict[str, str]:
    shuffled = sorted(session_ids)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    validation_count = max(1, round(count * 0.1))
    test_count = max(1, round(count * 0.1))
    if count - validation_count - test_count < 1:
        raise ValueError("Each class needs at least three independent recording sessions.")
    assignments = {session_id: "train" for session_id in shuffled}
    for session_id in shuffled[:test_count]:
        assignments[session_id] = "test"
    for session_id in shuffled[test_count : test_count + validation_count]:
        assignments[session_id] = "validation"
    return assignments


def prepare_training_manifest(
    accepted_manifest: Path,
    output_directory: Path,
    *,
    label_overrides: dict[str, str] | None = None,
    seed: int = 2026,
    minimum_sessions_per_class: int = 3,
    minimum_captures_per_session: int = 100,
    excluded_labels: set[str] | None = None,
    task: str = "signal",
) -> dict[str, object]:
    rows = read_jsonl(accepted_manifest)
    if not rows:
        raise ValueError("The accepted manifest contains no captures.")
    if task not in {"signal", "band"}:
        raise ValueError("task must be signal or band.")
    if minimum_captures_per_session < 1:
        raise ValueError("minimum_captures_per_session must be at least 1.")

    capture_count_by_session = Counter(str(row["session_id"]) for row in rows)
    excluded_small_sessions = {
        session_id: count
        for session_id, count in sorted(capture_count_by_session.items())
        if count < minimum_captures_per_session
    }
    rows = [
        row for row in rows
        if str(row["session_id"]) not in excluded_small_sessions
    ]
    if not rows:
        raise ValueError(
            "No sessions remain after requiring at least "
            f"{minimum_captures_per_session} accepted captures per session."
        )
    overrides = label_overrides or {}
    excluded = {str(label).strip() for label in (excluded_labels or set()) if str(label).strip()}
    session_labels: dict[str, str] = {}
    for row in rows:
        session_id = str(row["session_id"])
        label = (
            str(row.get("band_name", "Custom"))
            if task == "band"
            else overrides.get(session_id, str(row.get("label", "")))
        ).strip()
        if label in excluded:
            continue
        verified = label != "Custom" if task == "band" else is_verified_label(label)
        if not verified:
            raise ValueError(
                f"Session {session_id} has no verified {task} label."
                + (" Fill session_labels.json first." if task == "signal" else "")
            )
        previous = session_labels.setdefault(session_id, label)
        if previous != label:
            raise ValueError(f"Session {session_id} contains conflicting labels: {previous}, {label}.")

    sessions_by_label: dict[str, list[str]] = defaultdict(list)
    for session_id, label in session_labels.items():
        sessions_by_label[label].append(session_id)
    if len(sessions_by_label) < 2:
        raise ValueError("Supervised classification requires at least two verified classes.")
    insufficient = {
        label: len(sessions) for label, sessions in sessions_by_label.items()
        if len(sessions) < minimum_sessions_per_class
    }
    if insufficient:
        details = ", ".join(f"{label}={count}" for label, count in sorted(insufficient.items()))
        raise ValueError(
            f"Need at least {minimum_sessions_per_class} independent sessions per class; found {details}."
        )

    labels = sorted(sessions_by_label)
    class_index = {label: index for index, label in enumerate(labels)}
    split_by_session: dict[str, str] = {}
    for class_id, label in enumerate(labels):
        split_by_session.update(_session_splits(sessions_by_label[label], seed + class_id * 1009))

    prepared = []
    for row in rows:
        session_id = str(row["session_id"])
        if session_id not in session_labels:
            continue
        label = session_labels[session_id]
        prepared.append({
            **row,
            "label": label,
            "class_id": class_index[label],
            "training_split": split_by_session[session_id],
        })

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    write_jsonl(output_directory / "manifest.jsonl", prepared)
    (output_directory / "labels.json").write_text(
        json.dumps({"class_index": class_index, "labels": labels}, indent=2) + "\n",
        encoding="utf-8",
    )
    split_counts = Counter((str(row["training_split"]), str(row["label"])) for row in prepared)
    report: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(Path(accepted_manifest).resolve()),
        "capture_count": len(prepared),
        "session_count": len(session_labels),
        "class_count": len(labels),
        "class_index": class_index,
        "task": task,
        "excluded_labels": sorted(excluded),
        "sessions_per_class": {label: len(sessions_by_label[label]) for label in labels},
        "minimum_captures_per_session": minimum_captures_per_session,
        "excluded_small_sessions": excluded_small_sessions,
        "captures_per_split_and_class": {
            f"{split}/{label}": count for (split, label), count in sorted(split_counts.items())
        },
        "seed": seed,
        "leakage_check": "Each session appears in exactly one training_split.",
    }
    (output_directory / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
