"""Receive-only tuning presets. No synthetic signals or occupancy claims."""
from dataclasses import replace
from .receiver_config import ReceiverConfig
from .band_taxonomy import BAND_CLASSES

HARDWARE_BANDS = {band.name: band.center_frequency_hz for band in BAND_CLASSES}

def hardware_preset(name: str = "2.4 GHz", previous: ReceiverConfig | None = None) -> ReceiverConfig:
    config = ReceiverConfig(
        center_frequency_hz=HARDWARE_BANDS[name], sample_rate_hz=10e6,
        fft_size=4096, requested_rbw_hz=10e6 / 4096,
        preset_name=name, gain_db=40,
        lna_gain_db=24, vga_gain_db=16, amp_enabled=False,
        channel_bandwidth_hz=1e6, average_frames=8, dwell_ms=0,
    )
    if previous is not None:
        config = replace(config, lna_gain_db=previous.lna_gain_db,
                         vga_gain_db=previous.vga_gain_db, gain_db=previous.gain_db,
                         average_frames=previous.average_frames, dwell_ms=previous.dwell_ms,
                         waterfall_history=previous.waterfall_history)
    return config
