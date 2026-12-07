"""Receive-only HackRF IQ source using the native libhackrf C API.

This backend intentionally avoids the SoapySDR Python binding. On Windows,
libhackrf can be loaded directly from RadioConda's Library/bin directory and
the same native API used by hackrf_transfer is used for asynchronous RX.

RX only: this module never opens or starts a TX stream.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data_source import IQFrame


class HackRFUnavailableError(RuntimeError):
    """Raised when the native libhackrf receive backend cannot be used."""


@dataclass(frozen=True)
class HackRFDeviceInfo:
    driver: str
    hardware: str
    serial: str
    label: str


class _HackRFTransfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("buffer", ctypes.POINTER(ctypes.c_uint8)),
        ("buffer_length", ctypes.c_int),
        ("valid_length", ctypes.c_int),
        ("rx_ctx", ctypes.c_void_p),
        ("tx_ctx", ctypes.c_void_p),
    ]


class _NativeHackRF:
    """Small ctypes binding for the receive-only libhackrf API."""

    CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_HackRFTransfer))

    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        self._dll_dir_handles: list[Any] = []
        path = self._resolve_library_path(library_path)
        self.library_path = path
        if hasattr(os, "add_dll_directory"):
            try:
                self._dll_dir_handles.append(os.add_dll_directory(str(path.parent)))
            except OSError:
                pass
        try:
            self.dll = ctypes.CDLL(str(path))
        except OSError as error:
            raise HackRFUnavailableError(
                f"Could not load libhackrf from {path}: {error}"
            ) from error
        self._configure_signatures()

    @staticmethod
    def _resolve_library_path(
        library_path: str | os.PathLike[str] | None,
    ) -> Path:
        candidates: list[Path] = []
        if library_path:
            candidates.append(Path(library_path))

        env_path = os.environ.get("HACKRF_LIBHACKRF")
        if env_path:
            candidates.append(Path(env_path))

        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            candidates.append(Path(conda_prefix) / "Library" / "bin" / "hackrf-0.dll")

        # RadioConda is the environment used by the Windows setup documented
        # for this project. This path is only a fallback, not a requirement.
        candidates.append(Path(r"C:\RadioConda\Library\bin\hackrf-0.dll"))

        found = ctypes.util.find_library("hackrf")
        if found:
            candidates.append(Path(found))

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise HackRFUnavailableError(
            "libhackrf was not found. Set HACKRF_LIBHACKRF to the full path "
            "of hackrf-0.dll or install the HackRF host tools."
        )

    def _configure_signatures(self) -> None:
        c_int = ctypes.c_int
        u32 = ctypes.c_uint32
        u64 = ctypes.c_uint64
        pvoid = ctypes.c_void_p

        self.dll.hackrf_init.argtypes = []
        self.dll.hackrf_init.restype = c_int
        self.dll.hackrf_exit.argtypes = []
        self.dll.hackrf_exit.restype = c_int

        self.dll.hackrf_open.argtypes = [ctypes.POINTER(pvoid)]
        self.dll.hackrf_open.restype = c_int
        self.dll.hackrf_close.argtypes = [pvoid]
        self.dll.hackrf_close.restype = c_int

        self.dll.hackrf_set_freq.argtypes = [pvoid, u64]
        self.dll.hackrf_set_freq.restype = c_int
        self.dll.hackrf_set_sample_rate.argtypes = [pvoid, ctypes.c_double]
        self.dll.hackrf_set_sample_rate.restype = c_int
        self.dll.hackrf_set_baseband_filter_bandwidth.argtypes = [pvoid, u32]
        self.dll.hackrf_set_baseband_filter_bandwidth.restype = c_int
        self.dll.hackrf_set_lna_gain.argtypes = [pvoid, ctypes.c_uint32]
        self.dll.hackrf_set_lna_gain.restype = c_int
        self.dll.hackrf_set_vga_gain.argtypes = [pvoid, ctypes.c_uint32]
        self.dll.hackrf_set_vga_gain.restype = c_int
        self.dll.hackrf_set_amp_enable.argtypes = [pvoid, ctypes.c_uint8]
        self.dll.hackrf_set_amp_enable.restype = c_int

        self.dll.hackrf_start_rx.argtypes = [pvoid, self.CALLBACK, pvoid]
        self.dll.hackrf_start_rx.restype = c_int
        self.dll.hackrf_stop_rx.argtypes = [pvoid]
        self.dll.hackrf_stop_rx.restype = c_int
        self.dll.hackrf_is_streaming.argtypes = [pvoid]
        self.dll.hackrf_is_streaming.restype = c_int

        self.dll.hackrf_error_name.argtypes = [c_int]
        self.dll.hackrf_error_name.restype = ctypes.c_char_p

    def error_text(self, code: int) -> str:
        try:
            raw = self.dll.hackrf_error_name(int(code))
            return raw.decode(errors="replace") if raw else f"error {code}"
        except Exception:
            return f"error {code}"

    def check(self, code: int, operation: str) -> None:
        if int(code) != 0:
            raise HackRFUnavailableError(
                f"{operation} failed: {self.error_text(int(code))} ({int(code)})"
            )


class HackRFSource:
    """Continuous receive-only IQ source backed directly by libhackrf."""

    MIN_SAMPLE_RATE_HZ = 2_000_000.0
    MAX_SAMPLE_RATE_HZ = 20_000_000.0
    CHANNEL = 0
    _FILTER_BW_HZ = (
        1_750_000,
        2_500_000,
        3_500_000,
        5_000_000,
        5_500_000,
        6_000_000,
        7_000_000,
        8_000_000,
        9_000_000,
        10_000_000,
        12_000_000,
        14_000_000,
        15_000_000,
        20_000_000,
        24_000_000,
        28_000_000,
    )

    def __init__(
        self,
        center_frequency_hz: float,
        sample_rate_hz: float,
        gain_db: float = 0.0,
        bandwidth_hz: float | None = None,
        device_args: dict[str, str] | None = None,
        library_path: str | os.PathLike[str] | None = None,
        queue_blocks: int = 32,
        lna_gain_db: int | None = None,
        vga_gain_db: int | None = None,
        amp_enabled: bool = False,
    ) -> None:
        del device_args  # Native libhackrf opens the first available device.
        if (lna_gain_db is None) != (vga_gain_db is None):
            raise ValueError("Supply LNA and VGA together.")
        if lna_gain_db is not None and (lna_gain_db not in range(0, 41, 8) or vga_gain_db not in range(0, 63, 2)):
            raise ValueError("Invalid HackRF LNA/VGA gain steps.")
        self._lna_requested = lna_gain_db
        self._vga_requested = vga_gain_db
        self._amp_enabled = bool(amp_enabled)
        self._closed = False
        self._device = ctypes.c_void_p()
        for name, value in [("frequency", center_frequency_hz), ("sample rate", sample_rate_hz), ("gain", gain_db)]:
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not 1e6 <= center_frequency_hz <= 6e9 or sample_rate_hz <= 0:
            raise ValueError("Frequency must be 1 MHz–6 GHz and sample rate must be positive.")
        self._native = _NativeHackRF(library_path)
        self._queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=max(4, queue_blocks))
        self._pending = np.empty(0, dtype=np.complex64)
        self._pending_index = 0
        self._received_samples = 0
        self._expected_index: int | None = None
        self._preview_condition = threading.Condition()
        self._preview_block = None
        self._preview_end = -1
        # Rolling history of recent callback blocks so a live classifier can
        # request a long contiguous window (tens of ms) even in preview mode,
        # where the display path deliberately reads only the newest block.
        self._recent_blocks: deque[tuple[int, np.ndarray]] = deque()
        self._recent_total = 0
        self._recent_capacity = 2_200_000
        self._recent_lock = threading.Lock()
        self.skipped_samples = 0
        self.dropped_blocks = 0
        self._stream_error: BaseException | None = None
        self._lock = threading.Lock()
        self._callback = self._native.CALLBACK(self._rx_callback)

        self._actual_sample_rate_hz = self._clamp_sample_rate(sample_rate_hz)
        self._center_frequency_hz = float(center_frequency_hz)
        self._gain_db = max(0.0, min(102.0, float(gain_db)))

        self._native.check(self._native.dll.hackrf_init(), "hackrf_init")
        try:
            self._native.check(
                self._native.dll.hackrf_open(ctypes.byref(self._device)),
                "hackrf_open",
            )
            self._configure(center_frequency_hz, self._actual_sample_rate_hz,
                            self._gain_db, bandwidth_hz)
            self._native.check(
                self._native.dll.hackrf_start_rx(
                    self._device, self._callback, None
                ),
                "hackrf_start_rx",
            )
        except Exception:
            self.close()
            raise

    @classmethod
    def _clamp_sample_rate(cls, sample_rate_hz: float) -> float:
        return min(cls.MAX_SAMPLE_RATE_HZ, max(cls.MIN_SAMPLE_RATE_HZ, float(sample_rate_hz)))

    def _configure(
        self,
        center_frequency_hz: float,
        sample_rate_hz: float,
        gain_db: float,
        bandwidth_hz: float | None,
    ) -> None:
        self._native.check(
            self._native.dll.hackrf_set_sample_rate(
                self._device, ctypes.c_double(sample_rate_hz)
            ),
            "hackrf_set_sample_rate",
        )
        self._native.check(
            self._native.dll.hackrf_set_freq(
                self._device, ctypes.c_uint64(int(round(center_frequency_hz)))
            ),
            "hackrf_set_freq",
        )

        filter_bw = self._choose_filter_bandwidth(sample_rate_hz, bandwidth_hz)
        self._native.check(
            self._native.dll.hackrf_set_baseband_filter_bandwidth(
                self._device, ctypes.c_uint32(filter_bw)
            ),
            "hackrf_set_baseband_filter_bandwidth",
        )

        # Hardware gain is split across the RX IF (LNA) and baseband (VGA).
        # Keep the RF amplifier disabled to avoid an unexpected extra gain jump.
        lna = min(40, int(gain_db // 8.0) * 8)
        vga = min(62, max(0, int(round((gain_db - lna) / 2.0) * 2)))
        if self._lna_requested is not None:
            lna, vga = self._lna_requested, self._vga_requested
        self._native.check(
            self._native.dll.hackrf_set_lna_gain(self._device, ctypes.c_uint32(lna)),
            "hackrf_set_lna_gain",
        )
        self._native.check(
            self._native.dll.hackrf_set_vga_gain(self._device, ctypes.c_uint32(vga)),
            "hackrf_set_vga_gain",
        )
        self._native.check(
            self._native.dll.hackrf_set_amp_enable(self._device, ctypes.c_uint8(self._amp_enabled)),
            "hackrf_set_amp_enable",
        )

        self._actual_sample_rate_hz = sample_rate_hz
        self._center_frequency_hz = float(center_frequency_hz)
        self._gain_db = float(lna + vga)

    @classmethod
    def _choose_filter_bandwidth(
        cls, sample_rate_hz: float, requested_hz: float | None
    ) -> int:
        default_limit = 0.75 * float(sample_rate_hz)
        limit = min(float(sample_rate_hz), float(requested_hz) if requested_hz else default_limit)
        valid = [value for value in cls._FILTER_BW_HZ if value <= limit]
        return valid[-1] if valid else cls._FILTER_BW_HZ[0]

    def _rx_callback(self, transfer_ptr: ctypes.POINTER(_HackRFTransfer)) -> int:
        if self._closed:
            return 1
        try:
            transfer = transfer_ptr.contents
            valid_length = int(transfer.valid_length)
            if valid_length <= 0:
                return 0
            raw = ctypes.string_at(transfer.buffer, valid_length)
            iq = np.frombuffer(raw, dtype=np.int8)
            if iq.size < 2:
                return 0
            iq = iq[: iq.size - (iq.size % 2)].reshape(-1, 2)
            # HackRF CS8 is signed interleaved I/Q. Normalize to roughly
            # [-1, 1) so the existing FFT/measurement pipeline can consume it.
            samples = (
                iq[:, 0].astype(np.float32) / 128.0
                + 1j * iq[:, 1].astype(np.float32) / 128.0
            ).astype(np.complex64)

            block = (self._received_samples, samples)
            self._received_samples += samples.size
            with self._preview_condition:
                self._preview_block = (block[0], samples, time.monotonic())
                self._preview_condition.notify_all()
            with self._recent_lock:
                self._recent_blocks.append(block)
                self._recent_total += samples.size
                while self._recent_total > self._recent_capacity and len(self._recent_blocks) > 1:
                    self._recent_total -= self._recent_blocks.popleft()[1].size
            try:
                self._queue.put_nowait(block)
            except queue.Full:
                # Drop the oldest block rather than allowing USB callback
                # latency to grow without bound. The GUI is real-time, not an
                # archival recorder.
                try:
                    self._queue.get_nowait()
                    self.dropped_blocks += 1
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(block)
                except queue.Full:
                    pass
            return 0
        except BaseException as error:
            self._stream_error = error
            return 1

    @property
    def sample_rate_hz(self) -> float:
        return self._actual_sample_rate_hz

    def discard_buffer(self) -> None:
        """Resume at fresh IQ after Hold. Sample indices expose the discarded gap."""
        self._pending = np.empty(0, dtype=np.complex64)
        with self._preview_condition:
            self._preview_end = self._received_samples
        # Bounded drain even if callbacks continue to arrive.
        for _ in range(self._queue.maxsize):
            try:
                self._queue.get_nowait()
                self.dropped_blocks += 1
            except queue.Empty:
                break

    @property
    def center_frequency_hz(self) -> float:
        return self._center_frequency_hz

    def read_latest_samples(self, sample_count: int) -> IQFrame:
        """Preview the tail of the newest USB block, skipping old IQ deliberately.

        This is a sampled spectrum monitor, not a continuous IQ recorder.
        Each call waits for a newer callback rather than repeating an old FFT.
        """
        if sample_count <= 0:
            raise ValueError("sample_count must be positive.")
        with self._preview_condition:
            ready = self._preview_condition.wait_for(
                lambda: self._closed or (self._preview_block is not None and
                    self._preview_block[0] + self._preview_block[1].size > self._preview_end),
                timeout=2.0,
            )
            if self._closed:
                raise RuntimeError("Cannot read from a closed HackRF source.")
            if not ready:
                if self._stream_error is not None:
                    raise RuntimeError(f"HackRF RX callback failed: {self._stream_error}")
                raise RuntimeError("No fresh HackRF IQ arrived within 2 seconds. Check USB and other SDR applications.")
            index, samples, received_at = self._preview_block
            if samples.size < sample_count:
                raise ValueError("Preview FFT must fit in one USB callback block.")
            start = index + samples.size - sample_count
            gap = self._preview_end >= 0 and start != self._preview_end
            self.skipped_samples += max(0, start - max(0, self._preview_end))
            self._preview_end = index + samples.size
            return IQFrame(samples[-sample_count:].copy(), self.sample_rate_hz,
                           self.center_frequency_hz, start, gap, received_at)

    def read_recent_window(self, sample_count: int) -> IQFrame:
        """Return the most recent *contiguous* run of up to ``sample_count`` samples.

        Assembled from the rolling callback-block history, so a live classifier
        can analyse a long window (tens of ms) even in preview mode. The returned
        run never spans a dropped-block gap; if the newest contiguous run is
        shorter than requested, the shorter run is returned rather than blocking.
        """
        if sample_count <= 0:
            raise ValueError("sample_count must be positive.")
        with self._recent_lock:
            blocks = list(self._recent_blocks)
        collected: list[np.ndarray] = []
        total = 0
        expected_next: int | None = None
        start_index = 0
        for index, samples in reversed(blocks):
            if expected_next is not None and index + samples.size != expected_next:
                break  # a dropped-block gap ends the contiguous run
            collected.append(samples)
            total += samples.size
            expected_next = index
            start_index = index
            if total >= sample_count:
                break
        collected.reverse()
        buffer = np.concatenate(collected) if collected else np.empty(0, dtype=np.complex64)
        if buffer.size > sample_count:
            start_index += buffer.size - sample_count  # front trimmed to keep the newest run
            buffer = buffer[-sample_count:]
        return IQFrame(
            samples=buffer.copy(),
            sample_rate_hz=self._actual_sample_rate_hz,
            center_frequency_hz=self._center_frequency_hz,
            sample_index=start_index,
            discontinuity=False,
            received_at_monotonic=time.monotonic(),
        )

    @property
    def gain_db(self) -> float:
        return self._gain_db

    def read_samples(self, sample_count: int) -> IQFrame:
        if self._closed:
            raise RuntimeError("Cannot read from a closed HackRF source.")
        if sample_count <= 0:
            raise ValueError("sample_count must be greater than zero.")

        chunks: list[np.ndarray] = []
        total = 0
        first_index: int | None = None
        discontinuity = False

        if self._pending.size:
            take = min(sample_count, self._pending.size)
            first_index = self._pending_index
            chunks.append(self._pending[:take])
            self._pending = self._pending[take:].copy()
            self._pending_index += take
            total += take

        while total < sample_count:
            if self._stream_error is not None:
                raise RuntimeError(f"HackRF RX callback failed: {self._stream_error}")
            try:
                block_index, block = self._queue.get(timeout=2.0)
            except queue.Empty as error:
                # A callback may fail while this thread waits on the queue.
                # Preserve that cause instead of reporting a USB timeout.
                if self._stream_error is not None:
                    raise RuntimeError(f"HackRF RX callback failed: {self._stream_error}") from error
                streaming = int(self._native.dll.hackrf_is_streaming(self._device))
                phase = "No IQ samples arrived after RX startup" if self._received_samples == 0 else "IQ delivery stalled"
                raise RuntimeError(
                    f"{phase} (2 s timeout; received {self._received_samples:,} samples; "
                    f"native streaming status {streaming}; rate {self.sample_rate_hz / 1e6:g} MS/s). "
                    "Stop other SDR applications and run tools/hackrf_diagnostic.py to check native RX. "
                    "If the native tool also fails, reconnect the receiver and check the USB driver/connection."
                ) from error
            if first_index is not None and block_index != first_index + total:
                # Never concatenate samples from opposite sides of a gap into
                # one FFT. Discard the incomplete frame and restart here.
                chunks.clear()
                total = 0
                discontinuity = True
            if total == 0:
                first_index = block_index
            take = min(sample_count - total, block.size)
            chunks.append(block[:take])
            total += take
            if take < block.size:
                self._pending = block[take:].copy()
                self._pending_index = block_index + take

        samples = np.concatenate(chunks).astype(np.complex64, copy=False)
        discontinuity |= self._expected_index is not None and first_index != self._expected_index
        self._expected_index = first_index + sample_count
        return IQFrame(
            samples=samples,
            sample_rate_hz=self._actual_sample_rate_hz,
            center_frequency_hz=self._center_frequency_hz,
            sample_index=first_index,
            discontinuity=discontinuity,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._device:
                    try:
                        self._native.dll.hackrf_stop_rx(self._device)
                    except Exception:
                        pass
                    try:
                        self._native.dll.hackrf_close(self._device)
                    except Exception:
                        pass
            finally:
                self._device = ctypes.c_void_p()
                try:
                    self._native.dll.hackrf_exit()
                except Exception:
                    pass

    def __enter__(self) -> "HackRFSource":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def enumerate_hackrf(
    library_path: str | os.PathLike[str] | None = None,
) -> list[HackRFDeviceInfo]:
    """Probe for HackRF devices using native libhackrf, without starting RX."""

    native = _NativeHackRF(library_path)
    native.check(native.dll.hackrf_init(), "hackrf_init")
    device = ctypes.c_void_p()
    try:
        code = native.dll.hackrf_open(ctypes.byref(device))
        if int(code) == -5:  # HACKRF_ERROR_NOT_FOUND
            return []
        native.check(code, "hackrf_open (device probe; close other SDR applications if busy or access denied)")
        return [
            HackRFDeviceInfo(
                driver="hackrf",
                hardware="HackRF",
                serial="",
                label="HackRF RX device",
            )
        ]
    finally:
        if device:
            try:
                native.dll.hackrf_close(device)
            except Exception:
                pass
        try:
            native.dll.hackrf_exit()
        except Exception:
            pass
