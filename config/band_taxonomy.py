"""Stable dataset taxonomy for the seven receive bands exposed by the GUI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BandClass:
    class_id: int
    name: str
    center_frequency_hz: float
    minimum_frequency_hz: float
    maximum_frequency_hz: float


# These are application dataset ranges around the GUI presets. They identify
# capture context; they are not a claim about regulatory allocations.
BAND_CLASSES = (
    BandClass(0, "433 MHz", 433.920e6, 433.05e6, 434.79e6),
    BandClass(1, "868 MHz", 868.300e6, 863e6, 870e6),
    BandClass(2, "915 MHz", 915e6, 902e6, 928e6),
    BandClass(3, "1.2 GHz", 1240e6, 1200e6, 1300e6),
    BandClass(4, "2.4 GHz", 2450e6, 2400e6, 2500e6),
    BandClass(5, "5.2 GHz", 5200e6, 5150e6, 5350e6),
    BandClass(6, "5.8 GHz", 5800e6, 5725e6, 5875e6),
)
BAND_BY_NAME = {band.name: band for band in BAND_CLASSES}


def resolve_band(center_frequency_hz: float, preset_name: str | None = None) -> BandClass | None:
    """Resolve a GUI preset or tuned center to a stable dataset class."""
    if preset_name in BAND_BY_NAME:
        return BAND_BY_NAME[preset_name]
    matches = [
        band for band in BAND_CLASSES
        if band.minimum_frequency_hz <= center_frequency_hz <= band.maximum_frequency_hz
    ]
    if not matches:
        return None
    return min(matches, key=lambda band: abs(center_frequency_hz - band.center_frequency_hz))


def band_metadata(center_frequency_hz: float, preset_name: str | None = None) -> dict[str, object]:
    band = resolve_band(center_frequency_hz, preset_name)
    if band is None:
        return {
            "band_name": "Custom",
            "band_class_id": -1,
            "band_center_frequency_hz": None,
            "band_minimum_frequency_hz": None,
            "band_maximum_frequency_hz": None,
        }
    return {
        "band_name": band.name,
        "band_class_id": band.class_id,
        "band_center_frequency_hz": band.center_frequency_hz,
        "band_minimum_frequency_hz": band.minimum_frequency_hz,
        "band_maximum_frequency_hz": band.maximum_frequency_hz,
    }


def band_class_index() -> dict[str, int]:
    return {band.name: band.class_id for band in BAND_CLASSES}

