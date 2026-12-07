from __future__ import annotations

import numpy as np
import pytest

from config.band_taxonomy import BAND_CLASSES, band_class_index, band_metadata, resolve_band
from config.hardware_presets import HARDWARE_BANDS
from engines.iq_preprocessing import preprocess_band_example


def test_every_gui_preset_has_a_stable_band_class() -> None:
    assert list(HARDWARE_BANDS) == [band.name for band in BAND_CLASSES]
    assert band_class_index() == {band.name: band.class_id for band in BAND_CLASSES}
    for band in BAND_CLASSES:
        assert resolve_band(HARDWARE_BANDS[band.name], band.name) == band
        metadata = band_metadata(HARDWARE_BANDS[band.name])
        assert metadata["band_name"] == band.name
        assert metadata["band_class_id"] == band.class_id


def test_custom_tuning_is_inferred_only_inside_known_band_ranges() -> None:
    assert resolve_band(2_412_000_000.0).name == "2.4 GHz"
    assert resolve_band(5_220_000_000.0).name == "5.2 GHz"
    assert band_metadata(3_200_000_000.0)["band_class_id"] == -1


def test_band_training_example_returns_iq_and_target_without_metadata_leakage() -> None:
    samples = np.exp(2j * np.pi * np.arange(128) / 16).astype(np.complex64)
    iq, target = preprocess_band_example(
        samples,
        {"band_name": "5.2 GHz", "band_class_id": 5},
        target_samples=64,
    )
    assert iq.shape == (2, 64)
    assert target == 5
    with pytest.raises(ValueError, match="recognized"):
        preprocess_band_example(samples, {"band_class_id": -1})

