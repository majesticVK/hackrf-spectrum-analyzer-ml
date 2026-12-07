"""Receive-only native HackRF diagnostic for the SA application.

Uses the same libhackrf backend as HackRFSource. No TX API is called.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines.hackrf_source import HackRFSource, HackRFUnavailableError, enumerate_hackrf


def main() -> int:
    parser = argparse.ArgumentParser(description="Test receive-only HackRF IQ capture.")
    parser.add_argument("--frequency", type=float, default=100_000_000.0)
    parser.add_argument("--sample-rate", type=float, default=2_000_000.0)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--gain", type=float, default=0.0)
    parser.add_argument("--library", type=Path, default=None)
    args = parser.parse_args()

    try:
        devices = enumerate_hackrf(args.library)
        if not devices:
            print("[ERROR] No HackRF device detected through libhackrf.")
            return 2
        print("[OK] First available HackRF device found (single-device probe).")
        for index, device in enumerate(devices):
            print(f"  {index}: {device.label} | driver={device.driver}")

        with HackRFSource(
            center_frequency_hz=args.frequency,
            sample_rate_hz=args.sample_rate,
            gain_db=args.gain,
            library_path=args.library,
        ) as source:
            print("[OK] RX stream started; waiting for IQ samples.", flush=True)
            frame = source.read_samples(args.samples)
            rms = float((abs(frame.samples) ** 2).mean() ** 0.5)
            peak = float(abs(frame.samples).max())
            print("[OK] RX stream opened.")
            print(f"  center: {frame.center_frequency_hz / 1e6:.6f} MHz")
            print(f"  sample rate: {frame.sample_rate_hz / 1e6:.3f} MS/s")
            print(f"  samples: {frame.samples.size}")
            print(f"  IQ RMS: {rms:.6f}")
            print(f"  IQ peak: {peak:.6f}")
            print("[OK] Receive-only IQ capture complete.")
        return 0
    except (HackRFUnavailableError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
