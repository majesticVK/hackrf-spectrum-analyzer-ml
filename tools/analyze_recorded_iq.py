"""Find candidate RF frequencies in saved HackRF IQ, without the radio attached.

This reports energy above the local spectral floor, not a transmitter identity.
The absolute frequency comes from the recorded tuning center plus an FFT offset.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.band_taxonomy import resolve_band
from engines.dataset_storage import load_capture
from engines.detection_engine import SignalDetectionEngine
from engines.fft_engine import FFTSpectrumEngine


FIELDNAMES = (
    "session_id", "capture_id", "iq_path", "tuned_center_mhz", "candidate_center_mhz",
    "peak_frequency_mhz",
    "candidate_start_mhz", "candidate_end_mhz", "bandwidth_khz", "peak_above_floor_db",
    "band_name",
)


def analyze_capture(
    record: dict[str, object],
    dataset_root: Path,
    *,
    fft_size: int = 4096,
    frame_count: int = 32,
    threshold_db: float = 10.0,
    dc_exclusion_hz: float = 50_000.0,
    edge_exclusion_hz: float = 250_000.0,
    max_candidates: int = 5,
) -> list[dict[str, object]]:
    """Return the strongest candidate regions for one recorded IQ capture."""
    relative = str(record.get("source_iq_path") or record.get("iq_path") or "")
    if not relative:
        raise ValueError("Capture record has no IQ path.")
    root = dataset_root.resolve()
    iq_path = (root / relative).resolve()
    if not iq_path.is_relative_to(root):
        raise ValueError(f"IQ path escapes the dataset directory: {relative}")
    samples = load_capture(iq_path)  # complex64, decoding CS8 int8 if needed
    if samples.size < fft_size:
        raise ValueError(f"IQ capture is shorter than {fft_size} samples: {iq_path}")
    sample_rate_hz = float(record["sample_rate_hz"])
    tuned_center_hz = float(record["center_frequency_hz"])
    count = min(frame_count, max(1, samples.size // fft_size))
    starts = np.linspace(0, samples.size - fft_size, count, dtype=np.int64)
    spectrum = FFTSpectrumEngine(fft_size, sample_rate_hz, average_frames=count)
    for start in starts:
        offsets_hz, power_db = spectrum.process(samples[int(start) : int(start) + fft_size])

    # A receiver's DC spur and sampling-span edges can masquerade as RF signals.
    # The edge guard also avoids claiming peaks where analog filtering/aliasing
    # makes the exact signal frequency less trustworthy.
    usable = (
        (np.abs(offsets_hz) >= dc_exclusion_hz)
        & (np.abs(offsets_hz) < sample_rate_hz / 2.0 - edge_exclusion_hz)
    )
    if not np.any(usable):
        raise ValueError("DC and edge exclusions cover the whole sampled span.")
    detection_power_db = power_db.copy()
    noise_floor_db = float(np.median(detection_power_db[usable]))
    detection_power_db[~usable] = noise_floor_db
    detector = SignalDetectionEngine(detection_threshold_db=threshold_db)
    detections = detector.detect(offsets_hz, detection_power_db)
    strongest = sorted(
        detections, key=lambda detection: detection.peak_power_db, reverse=True
    )[:max_candidates]

    results: list[dict[str, object]] = []
    for detection in strongest:
        candidate_hz = tuned_center_hz + detection.center_frequency_hz
        in_region = (
            (offsets_hz >= detection.start_frequency_hz)
            & (offsets_hz <= detection.end_frequency_hz)
        )
        region_offsets = offsets_hz[in_region]
        region_power_db = detection_power_db[in_region]
        peak_hz = tuned_center_hz + float(region_offsets[np.argmax(region_power_db)])
        band = resolve_band(peak_hz)
        results.append({
            "session_id": str(record.get("session_id", "")),
            "capture_id": str(record.get("capture_id", "")),
            "iq_path": relative,
            "tuned_center_mhz": round(tuned_center_hz / 1e6, 6),
            "candidate_center_mhz": round(candidate_hz / 1e6, 6),
            "peak_frequency_mhz": round(peak_hz / 1e6, 6),
            "candidate_start_mhz": round((tuned_center_hz + detection.start_frequency_hz) / 1e6, 6),
            "candidate_end_mhz": round((tuned_center_hz + detection.end_frequency_hz) / 1e6, 6),
            "bandwidth_khz": round(detection.bandwidth_hz / 1e3, 3),
            "peak_above_floor_db": round(detection.peak_power_db - noise_floor_db, 2),
            "band_name": band.name if band is not None else "Custom",
        })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--band", type=str, default=None, help="Only analyze this recorded band name.")
    parser.add_argument("--session", type=str, default=None, help="Only analyze this session ID.")
    parser.add_argument("--limit", type=int, default=5, help="Maximum captures to scan (default: 5).")
    parser.add_argument("--fft-size", type=int, default=4096)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--threshold-db", type=float, default=10.0)
    parser.add_argument("--dc-exclusion-khz", type=float, default=50.0)
    parser.add_argument("--edge-exclusion-khz", type=float, default=250.0)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--print-limit", type=int, default=20, help="Console rows; CSV still saves all (default: 20).")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV report path.")
    args = parser.parse_args(argv)
    if args.limit <= 0 or args.frames <= 0 or args.max_candidates <= 0:
        parser.error("--limit, --frames and --max-candidates must be positive")
    if (args.fft_size < 2 or args.threshold_db < 0 or args.dc_exclusion_khz < 0
            or args.edge_exclusion_khz < 0 or args.print_limit < 0):
        parser.error("FFT size must be at least 2; thresholds and print limit cannot be negative")
    dataset_root = args.dataset.resolve()
    manifest = args.manifest or dataset_root / "manifest.jsonl"
    results: list[dict[str, object]] = []
    scanned = 0
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if args.band is not None and record.get("band_name") != args.band:
                continue
            if args.session is not None and record.get("session_id") != args.session:
                continue
            results.extend(analyze_capture(
                record, dataset_root, fft_size=args.fft_size, frame_count=args.frames,
                threshold_db=args.threshold_db,
                dc_exclusion_hz=args.dc_exclusion_khz * 1e3,
                edge_exclusion_hz=args.edge_exclusion_khz * 1e3,
                max_candidates=args.max_candidates,
            ))
            scanned += 1
            if scanned >= args.limit:
                break
    if scanned == 0:
        parser.error("No captures matched the requested band/session.")

    print(f"Scanned {scanned} saved capture(s); {len(results)} candidate region(s).")
    for row in results[:args.print_limit]:
        print(
            f"peak {row['peak_frequency_mhz']:.6f} MHz | {row['band_name']} | "
            f"region center {row['candidate_center_mhz']:.6f} MHz | "
            f"width {row['bandwidth_khz']:.1f} kHz | "
            f"{row['peak_above_floor_db']:.1f} dB above floor | {row['iq_path']}"
        )
    if len(results) > args.print_limit:
        print(f"Showing {args.print_limit} of {len(results)} candidates; see the CSV for all rows.")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(results)
        print(f"CSV: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
