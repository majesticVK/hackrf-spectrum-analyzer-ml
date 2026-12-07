from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engines.data_source import IQFrame
from engines.dataset_storage import IQDatasetSessionWriter
from tools.iq_dataset_capture import (
    CaptureSettings,
    capture_dataset,
    safe_label,
    split_for_session,
)


class FakeSource:
    def __init__(self, **kwargs):
        self.sample_rate_hz = kwargs["sample_rate_hz"]
        self.center_frequency_hz = kwargs["center_frequency_hz"]
        self.index = 0
        self.dropped_blocks = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read_samples(self, count):
        n = np.arange(count, dtype=np.float32)
        samples = ((n % 32) / 64 + 1j * ((n + 5) % 32) / 64).astype(np.complex64)
        frame = IQFrame(samples, self.sample_rate_hz, self.center_frequency_hz, self.index, False)
        self.index += count
        return frame


def test_capture_writes_atomic_dataset_and_manifest(tmp_path: Path) -> None:
    settings = CaptureSettings(
        label="Wi-Fi test",
        center_frequency_hz=2.45e9,
        sample_rate_hz=8e6,
        samples_per_capture=64,
        capture_count=3,
        split="train",
        minimum_free_gb=0,
    )
    summary = capture_dataset(
        tmp_path / "dataset",
        settings,
        session_id="session_a",
        source_factory=FakeSource,
    )
    assert summary["completed_capture_count"] == 3
    session = tmp_path / "dataset/captures/train/wi-fi_test/session_a"
    arrays = sorted(session.glob("iq_*.npy"))
    assert len(arrays) == 3
    stored = np.load(arrays[0], allow_pickle=False)
    assert stored.dtype == np.int8          # CS8 storage: 4x smaller than complex64
    assert stored.shape == (64, 2)
    from engines.dataset_storage import as_complex
    assert as_complex(stored).shape == (64,)  # decodes back to complex IQ
    rows = [json.loads(line) for line in (tmp_path / "dataset/manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert {row["session_id"] for row in rows} == {"session_a"}
    assert [row["sample_index"] for row in rows] == [0, 64, 128]
    assert not list((tmp_path / "dataset").rglob("*.partial"))


def test_labels_and_session_splits_are_safe_and_stable() -> None:
    assert safe_label("  Wi-Fi / Channel 6 ") == "wi-fi_channel_6"
    assert split_for_session("same") == split_for_session("same")
    assert split_for_session("same") in {"train", "validation", "test"}
    with pytest.raises(ValueError):
        safe_label("***")


def test_settings_reject_invalid_hardware_gain() -> None:
    settings = CaptureSettings("x", 915e6, 8e6, lna_gain_db=10)
    with pytest.raises(ValueError, match="LNA"):
        settings.validate()


def test_open_ended_session_writer_finishes_summary(tmp_path: Path) -> None:
    writer = IQDatasetSessionWriter(
        tmp_path / "dataset",
        label="Drone control",
        center_frequency_hz=2.45e9,
        requested_sample_rate_hz=8e6,
        lna_gain_db=24,
        vga_gain_db=16,
        amp_enabled=False,
        samples_per_capture=64,
        minimum_free_gb=0,
        split="train",
        session_id="gui_session",
    )
    source = FakeSource(sample_rate_hz=8e6, center_frequency_hz=2.45e9)
    writer.write_frame(source.read_samples(64), dropped_blocks=2)
    status = writer.close()

    assert not status.active
    assert status.completed_capture_count == 1
    session = tmp_path / "dataset/captures/train/drone_control/gui_session"
    record = json.loads((session / "iq_000000.json").read_text())
    summary = json.loads((session / "summary.json").read_text())
    assert record["dropped_callback_blocks_total"] == 2
    assert record["band_name"] == "2.4 GHz"
    assert record["band_class_id"] == 4
    assert summary["completed_capture_count"] == 1
    assert not list((tmp_path / "dataset").rglob("*.partial"))
