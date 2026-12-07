"""Capture labelled, receive-only HackRF IQ windows for ML datasets.

The recorder is intentionally independent of the desktop GUI. Every session is
assigned to one train/validation/test split so windows from the same RF capture
cannot accidentally appear in both training and evaluation data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Callable
import uuid

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines.hackrf_source import HackRFSource, HackRFUnavailableError
from config.band_taxonomy import BAND_BY_NAME, band_metadata
from engines.dataset_storage import (
    _append_manifest,
    _atomic_json,
    _atomic_npy,
    _capture_stats,
    safe_label,
    split_for_session,
)


DEFAULT_SAMPLES = 1_048_576
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CaptureSettings:
    label: str
    center_frequency_hz: float
    sample_rate_hz: float
    samples_per_capture: int = DEFAULT_SAMPLES
    capture_count: int = 10
    lna_gain_db: int = 24
    vga_gain_db: int = 16
    amp_enabled: bool = False
    split: str = "auto"
    minimum_free_gb: float = 5.0
    band_name: str = "auto"

    def validate(self) -> None:
        if not self.label.strip():
            raise ValueError("label must not be empty")
        if not 1e6 <= self.center_frequency_hz <= 6e9:
            raise ValueError("center frequency must be between 1 MHz and 6 GHz")
        if not 2e6 <= self.sample_rate_hz <= 20e6:
            raise ValueError("sample rate must be between 2 and 20 MS/s")
        if self.samples_per_capture <= 0 or self.capture_count <= 0:
            raise ValueError("samples-per-capture and count must be positive")
        if self.lna_gain_db not in range(0, 41, 8):
            raise ValueError("LNA gain must be 0-40 dB in steps of 8")
        if self.vga_gain_db not in range(0, 63, 2):
            raise ValueError("VGA gain must be 0-62 dB in steps of 2")
        if self.split not in {"auto", "train", "validation", "test"}:
            raise ValueError("split must be auto, train, validation, or test")
        if self.minimum_free_gb < 0:
            raise ValueError("minimum-free-gb cannot be negative")
        if self.band_name != "auto" and self.band_name not in BAND_BY_NAME:
            raise ValueError("band must be auto or one of the GUI band names")


def estimated_bytes(settings: CaptureSettings) -> int:
    """Conservative data estimate; CS8 storage uses two signed bytes per sample."""
    return settings.samples_per_capture * settings.capture_count * 2


def capture_dataset(
    output_root: Path,
    settings: CaptureSettings,
    *,
    library_path: Path | None = None,
    session_id: str | None = None,
    source_factory: Callable[..., object] = HackRFSource,
) -> dict[str, object]:
    """Capture a complete labelled session and return its summary."""
    settings.validate()
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output_root).free
    required = estimated_bytes(settings)
    reserve = int(settings.minimum_free_gb * 1024**3)
    if free_bytes - required < reserve:
        raise OSError(
            f"Not enough free space: capture needs about {required / 1024**3:.2f} GiB "
            f"and must leave {settings.minimum_free_gb:.2f} GiB free."
        )

    created_at = datetime.now(timezone.utc)
    session_id = session_id or f"{created_at:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    split = split_for_session(session_id) if settings.split == "auto" else settings.split
    label_slug = safe_label(settings.label)
    session_dir = output_root / "captures" / split / label_slug / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / "manifest.jsonl"

    base = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "split": split,
        "label": settings.label,
        "label_slug": label_slug,
        "source": "hackrf",
        "center_frequency_hz": settings.center_frequency_hz,
        "requested_sample_rate_hz": settings.sample_rate_hz,
        "samples_per_capture": settings.samples_per_capture,
        "lna_gain_db": settings.lna_gain_db,
        "vga_gain_db": settings.vga_gain_db,
        "amp_enabled": settings.amp_enabled,
        "created_at_utc": created_at.isoformat(),
        **band_metadata(
            settings.center_frequency_hz,
            None if settings.band_name == "auto" else settings.band_name,
        ),
    }
    _atomic_json(session_dir / "session.json", {**base, "requested_capture_count": settings.capture_count})

    records: list[dict[str, object]] = []
    interrupted = False
    started = time.monotonic()
    try:
        with source_factory(
            center_frequency_hz=settings.center_frequency_hz,
            sample_rate_hz=settings.sample_rate_hz,
            gain_db=settings.lna_gain_db + settings.vga_gain_db,
            lna_gain_db=settings.lna_gain_db,
            vga_gain_db=settings.vga_gain_db,
            amp_enabled=settings.amp_enabled,
            library_path=library_path,
            queue_blocks=32,
        ) as source:
            for index in range(settings.capture_count):
                frame = source.read_samples(settings.samples_per_capture)
                capture_id = f"{index:06d}"
                data_path = session_dir / f"iq_{capture_id}.npy"
                metadata_path = session_dir / f"iq_{capture_id}.json"
                _atomic_npy(data_path, frame.samples)
                relative_data = data_path.relative_to(output_root).as_posix()
                relative_metadata = metadata_path.relative_to(output_root).as_posix()
                record: dict[str, object] = {
                    **base,
                    "capture_id": capture_id,
                    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                    "iq_path": relative_data,
                    "metadata_path": relative_metadata,
                    "dtype": "int8_iq",
                    "sample_count": int(frame.samples.size),
                    "sample_rate_hz": float(frame.sample_rate_hz),
                    "center_frequency_hz": float(frame.center_frequency_hz),
                    "sample_index": frame.sample_index,
                    "discontinuity_before_capture": bool(frame.discontinuity),
                    "duration_s": float(frame.samples.size / frame.sample_rate_hz),
                    "dropped_callback_blocks_total": int(getattr(source, "dropped_blocks", 0)),
                    **_capture_stats(frame.samples),
                }
                _atomic_json(metadata_path, record)
                _append_manifest(manifest_path, record)
                records.append(record)
                print(
                    f"[{index + 1}/{settings.capture_count}] {relative_data} | "
                    f"RMS {record['rms']:.5f} | peak {record['peak']:.5f} | "
                    f"gap-before={record['discontinuity_before_capture']}",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True

    summary: dict[str, object] = {
        **base,
        "completed_capture_count": len(records),
        "requested_capture_count": settings.capture_count,
        "interrupted": interrupted,
        "elapsed_s": time.monotonic() - started,
        "stored_bytes": sum((output_root / str(row["iq_path"])).stat().st_size for row in records),
        "manifest": manifest_path.relative_to(output_root).as_posix(),
    }
    _atomic_json(session_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture labelled, receive-only HackRF IQ windows for machine learning."
    )
    parser.add_argument("--label", required=True, help="Ground-truth class, e.g. wifi or background_noise")
    parser.add_argument("--frequency", type=float, required=True, help="Center frequency in Hz")
    parser.add_argument("--sample-rate", type=float, default=10_000_000.0, help="Samples per second")
    parser.add_argument("--samples-per-capture", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--lna", type=int, default=24, help="LNA gain: 0-40 dB, step 8")
    parser.add_argument("--vga", type=int, default=16, help="VGA gain: 0-62 dB, step 2")
    parser.add_argument("--amp", action="store_true", help="Enable HackRF RF amplifier")
    parser.add_argument("--split", choices=["auto", "train", "validation", "test"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    parser.add_argument("--minimum-free-gb", type=float, default=5.0)
    parser.add_argument("--band", choices=["auto", *BAND_BY_NAME], default="auto")
    parser.add_argument("--library", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = CaptureSettings(
        label=args.label,
        center_frequency_hz=args.frequency,
        sample_rate_hz=args.sample_rate,
        samples_per_capture=args.samples_per_capture,
        capture_count=args.count,
        lna_gain_db=args.lna,
        vga_gain_db=args.vga,
        amp_enabled=args.amp,
        split=args.split,
        minimum_free_gb=args.minimum_free_gb,
        band_name=args.band,
    )
    print(
        f"Planned data: {estimated_bytes(settings) / 1024**3:.3f} GiB | "
        f"{settings.capture_count} captures x {settings.samples_per_capture:,} samples",
        flush=True,
    )
    try:
        summary = capture_dataset(args.output, settings, library_path=args.library)
    except (HackRFUnavailableError, RuntimeError, ValueError, OSError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 130 if summary["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
