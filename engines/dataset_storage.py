"""Atomic, session-oriented storage for labelled IQ training examples."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid

import numpy as np

from config.band_taxonomy import band_metadata
from .data_source import IQFrame


SCHEMA_VERSION = 1
DEFAULT_SAMPLES_PER_CAPTURE = 1_048_576
DEFAULT_MINIMUM_FREE_GB = 5.0
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "dataset"


def encode_cs8(samples: np.ndarray) -> np.ndarray:
    """Pack complex IQ (normalized to ~[-1, 1)) into signed 8-bit CS8 ``(N, 2)``.

    HackRF captures are only 8-bit, so complex64 storage wastes 4x the space.
    Rounding ``sample * 128`` is exactly reversible for the values the receiver
    produces, so this is lossless for HackRF data.
    """
    samples = np.asarray(samples)
    real = np.clip(np.round(samples.real * 128.0), -128, 127).astype(np.int8)
    imag = np.clip(np.round(samples.imag * 128.0), -128, 127).astype(np.int8)
    return np.stack((real, imag), axis=1)


def decode_cs8(raw: np.ndarray) -> np.ndarray:
    """Convert CS8 ``(N, 2)`` int8 back to complex64, matching the /128 RX scaling."""
    raw = np.asarray(raw)
    return ((raw[:, 0].astype(np.float32) + 1j * raw[:, 1].astype(np.float32)) / 128.0).astype(np.complex64)


def as_complex(stored: np.ndarray) -> np.ndarray:
    """Return complex64 IQ from either legacy complex storage or CS8 int8 ``(N, 2)``."""
    stored = np.asarray(stored)
    if np.iscomplexobj(stored):
        return stored.astype(np.complex64, copy=False)
    if stored.ndim == 2 and stored.shape[1] == 2:
        return decode_cs8(stored)
    raise ValueError("Unrecognized IQ capture: expected complex or CS8 (N, 2) int8.")


def load_capture(path, *, mmap: bool = False) -> np.ndarray:
    """Load one capture file as complex64, accepting both storage formats."""
    stored = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    return as_complex(stored)


def safe_label(value: str) -> str:
    """Return a directory-safe class name while preserving the original label in JSON."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("._-").lower()
    if not slug:
        raise ValueError("Dataset label must contain at least one letter or number.")
    return slug[:80]


def split_for_session(session_id: str) -> str:
    """Assign a whole session to a deterministic 80/10/10 split."""
    bucket = int.from_bytes(hashlib.sha256(session_id.encode("utf-8")).digest()[:4], "big") % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def _atomic_npy(path: Path, samples: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, encode_cs8(samples), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _append_manifest(path: Path, payload: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _capture_stats(samples: np.ndarray) -> dict[str, float]:
    magnitude = np.abs(samples)
    return {
        "mean_i": float(np.mean(samples.real)),
        "mean_q": float(np.mean(samples.imag)),
        "rms": float(np.sqrt(np.mean(magnitude**2))),
        "peak": float(np.max(magnitude)),
        "component_clip_fraction": float(
            np.mean((np.abs(samples.real) >= 127 / 128) | (np.abs(samples.imag) >= 127 / 128))
        ),
    }


@dataclass(frozen=True)
class RecordingStatus:
    """Small immutable snapshot safe to pass from a worker to the Qt GUI."""

    active: bool
    label: str
    session_id: str
    split: str
    completed_capture_count: int
    stored_bytes: int
    session_directory: str


class IQDatasetSessionWriter:
    """Write an open-ended stream of IQ frames as one labelled dataset session."""

    def __init__(
        self,
        output_root: Path,
        *,
        label: str,
        center_frequency_hz: float,
        requested_sample_rate_hz: float,
        lna_gain_db: int | None,
        vga_gain_db: int | None,
        amp_enabled: bool,
        band_name: str | None = None,
        samples_per_capture: int = DEFAULT_SAMPLES_PER_CAPTURE,
        minimum_free_gb: float = DEFAULT_MINIMUM_FREE_GB,
        split: str = "auto",
        session_id: str | None = None,
    ) -> None:
        if samples_per_capture <= 0:
            raise ValueError("samples_per_capture must be positive.")
        if minimum_free_gb < 0:
            raise ValueError("minimum_free_gb cannot be negative.")
        if split not in {"auto", "train", "validation", "test"}:
            raise ValueError("split must be auto, train, validation, or test.")

        self.output_root = Path(output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.label = label.strip()
        self.label_slug = safe_label(label)
        self.samples_per_capture = int(samples_per_capture)
        self.minimum_free_bytes = int(minimum_free_gb * 1024**3)
        self._check_free_space()

        created_at = datetime.now(timezone.utc)
        self.session_id = session_id or f"{created_at:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
        self.split = split_for_session(self.session_id) if split == "auto" else split
        self.session_directory = (
            self.output_root / "captures" / self.split / self.label_slug / self.session_id
        )
        self.session_directory.mkdir(parents=True, exist_ok=False)
        self.manifest_path = self.output_root / "manifest.jsonl"
        self.completed_capture_count = 0
        self.stored_bytes = 0
        self._closed = False
        self._started = time.monotonic()
        self._base: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "split": self.split,
            "label": self.label,
            "label_slug": self.label_slug,
            "source": "hackrf",
            "center_frequency_hz": float(center_frequency_hz),
            "requested_sample_rate_hz": float(requested_sample_rate_hz),
            "samples_per_capture": self.samples_per_capture,
            "lna_gain_db": lna_gain_db,
            "vga_gain_db": vga_gain_db,
            "amp_enabled": bool(amp_enabled),
            "created_at_utc": created_at.isoformat(),
            **band_metadata(center_frequency_hz, band_name),
        }
        _atomic_json(
            self.session_directory / "session.json",
            {**self._base, "recording_mode": "open_ended_gui"},
        )

    def _check_free_space(self) -> None:
        next_capture_bytes = self.samples_per_capture * 2  # CS8: 2 signed bytes per IQ sample
        free_bytes = shutil.disk_usage(self.output_root).free
        if free_bytes - next_capture_bytes < self.minimum_free_bytes:
            raise OSError(
                f"Recording stopped before disk space became unsafe. Need room for the next "
                f"{next_capture_bytes / 1024**2:.1f} MiB capture while leaving "
                f"{self.minimum_free_bytes / 1024**3:.1f} GiB free."
            )

    @property
    def status(self) -> RecordingStatus:
        return RecordingStatus(
            active=not self._closed,
            label=self.label,
            session_id=self.session_id,
            split=self.split,
            completed_capture_count=self.completed_capture_count,
            stored_bytes=self.stored_bytes,
            session_directory=str(self.session_directory),
        )

    def write_frame(self, frame: IQFrame, *, dropped_blocks: int = 0) -> dict[str, object]:
        if self._closed:
            raise RuntimeError("Cannot write to a closed dataset session.")
        if frame.samples.size != self.samples_per_capture:
            raise ValueError(
                f"Expected {self.samples_per_capture:,} IQ samples, got {frame.samples.size:,}."
            )
        self._check_free_space()

        capture_id = f"{self.completed_capture_count:06d}"
        data_path = self.session_directory / f"iq_{capture_id}.npy"
        metadata_path = self.session_directory / f"iq_{capture_id}.json"
        _atomic_npy(data_path, frame.samples)
        record: dict[str, object] = {
            **self._base,
            "capture_id": capture_id,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "iq_path": data_path.relative_to(self.output_root).as_posix(),
            "metadata_path": metadata_path.relative_to(self.output_root).as_posix(),
            "dtype": "int8_iq",
            "sample_count": int(frame.samples.size),
            "sample_rate_hz": float(frame.sample_rate_hz),
            "center_frequency_hz": float(frame.center_frequency_hz),
            "sample_index": frame.sample_index,
            "discontinuity_before_capture": bool(frame.discontinuity),
            "duration_s": float(frame.samples.size / frame.sample_rate_hz),
            "dropped_callback_blocks_total": int(dropped_blocks),
            **_capture_stats(frame.samples),
        }
        _atomic_json(metadata_path, record)
        _append_manifest(self.manifest_path, record)
        self.completed_capture_count += 1
        self.stored_bytes += data_path.stat().st_size
        return record

    def close(self, *, interrupted: bool = False) -> RecordingStatus:
        if not self._closed:
            self._closed = True
            summary: dict[str, object] = {
                **self._base,
                "completed_capture_count": self.completed_capture_count,
                "interrupted": bool(interrupted),
                "elapsed_s": time.monotonic() - self._started,
                "stored_bytes": self.stored_bytes,
                "manifest": self.manifest_path.relative_to(self.output_root).as_posix(),
            }
            _atomic_json(self.session_directory / "summary.json", summary)
        return self.status
