"""Application configuration."""

from .receiver_config import ReceiverConfig, fft_size_for_rbw

__all__ = [
    "ReceiverConfig",
    "fft_size_for_rbw",
]
