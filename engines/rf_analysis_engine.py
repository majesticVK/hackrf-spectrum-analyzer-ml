"""Passive, descriptive feature tracking for detected spectrum regions.

This module turns successive candidate regions into simple time histories. It
does not decode content, classify devices, identify transmitters, transmit, or
alter RF signals. A "track" is only a convenient grouping of nearby detected
energy regions over time; it is not a claim about the source of that energy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .detection_engine import DetectedSignal


@dataclass(frozen=True)
class FeatureSet:
    """Descriptive features observed for one passively tracked energy region.

    ``duration_s`` is the elapsed observation time from the first detected
    frame to the most recent detected frame, including any gaps. Burst duration
    is the average contiguous on-time; burst interval is the average silent
    gap from one burst ending to the next beginning. Values are ``None`` until
    there is enough timing history to calculate them.
    """

    track_id: int
    center_frequency_hz: float
    bandwidth_hz: float
    peak_power_db: float
    duration_s: float
    burst_duration_s: float | None
    burst_interval_s: float | None
    frequency_stability_hz: float
    frequency_movement_net_hz: float
    frequency_movement_mean_step_hz: float
    occupied_bandwidth_hz: float
    spectral_occupancy_percent: float


@dataclass
class _Track:
    """Internal history for a candidate energy region."""

    track_id: int
    first_seen_s: float
    last_seen_s: float
    centers_hz: list[float] = field(default_factory=list)
    bandwidths_hz: list[float] = field(default_factory=list)
    peak_powers_db: list[float] = field(default_factory=list)
    occupied_bandwidths_hz: list[float] = field(default_factory=list)
    burst_active: bool = True
    current_burst_start_s: float = 0.0
    completed_burst_durations_s: list[float] = field(default_factory=list)
    burst_intervals_s: list[float] = field(default_factory=list)
    last_burst_end_s: float | None = None


class RFAnalysisEngine:
    """Accumulate passive signal characteristics from detection/spectrum frames.

    ``frame_duration_s`` is the real-time duration represented by each input
    spectrum frame. ``association_tolerance_hz`` controls how far a candidate
    may move between observations while still being considered one track. The
    default uses the larger of the old and new detected bandwidths. Increase
    it for signals expected to move across frequency.
    """

    def __init__(
        self,
        frame_duration_s: float,
        association_tolerance_hz: float | None = None,
        max_track_gap_s: float | None = None,
        occupied_power_percent: float = 0.99,
        max_tracks: int | None = 4096,
    ) -> None:
        if frame_duration_s <= 0.0:
            raise ValueError("frame_duration_s must be greater than zero.")
        if association_tolerance_hz is not None and association_tolerance_hz < 0.0:
            raise ValueError("association_tolerance_hz cannot be negative.")
        if max_track_gap_s is not None and max_track_gap_s < 0.0:
            raise ValueError("max_track_gap_s cannot be negative.")
        if not 0.0 < occupied_power_percent <= 1.0:
            raise ValueError("occupied_power_percent must be greater than zero and at most one.")
        if max_tracks is not None and max_tracks <= 0:
            raise ValueError("max_tracks must be a positive integer or None.")

        self.frame_duration_s = float(frame_duration_s)
        self.association_tolerance_hz = association_tolerance_hz
        self.max_track_gap_s = (
            float(max_track_gap_s) if max_track_gap_s is not None else self.frame_duration_s * 10.0
        )
        self.occupied_power_percent = float(occupied_power_percent)
        self.max_tracks = max_tracks
        self._tracks: list[_Track] = []
        self._next_track_id = 1
        self._last_timestamp_s: float | None = None
        self._frequency_span_hz: float | None = None

    def update(
        self,
        detections: Sequence[DetectedSignal],
        frequency_offsets_hz: np.ndarray,
        power_spectrum_db: np.ndarray,
        timestamp_s: float,
    ) -> list[FeatureSet]:
        """Add one spectrum frame and return feature sets for all known tracks.

        ``timestamp_s`` is the start time of this frame and must be monotonic.
        The spectrum is used to estimate each region's 99%-style occupied
        bandwidth after subtracting the frame's median noise power.
        """

        frequencies, power_db = self._validate_spectrum(frequency_offsets_hz, power_spectrum_db)
        self._frequency_span_hz = float(frequencies[-1] - frequencies[0])
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite.")
        if self._last_timestamp_s is not None and timestamp_s < self._last_timestamp_s:
            raise ValueError("timestamp_s must not move backwards.")

        noise_floor_db = float(np.median(power_db))
        used_track_ids: set[int] = set()
        matched_track_ids: set[int] = set()
        for detection in detections:
            track = self._match_track(detection, timestamp_s, used_track_ids)
            if track is None:
                track = self._new_track(detection, timestamp_s)
            else:
                # A gap longer than one frame means a preceding burst ended,
                # even if the track remains close enough to associate later.
                if track.burst_active and timestamp_s - track.last_seen_s > self.frame_duration_s * 1.5:
                    self._finish_burst(track)
                if not track.burst_active:
                    self._start_burst(track, timestamp_s)

            occupied_bandwidth_hz = self._occupied_bandwidth_hz(
                frequencies, power_db, detection, noise_floor_db
            )
            self._append_observation(track, detection, occupied_bandwidth_hz, timestamp_s)
            used_track_ids.add(track.track_id)
            matched_track_ids.add(track.track_id)

        # Any currently active, unmatched track has just encountered an absent
        # frame. Mark its burst complete at the end of its last present frame.
        for track in self._tracks:
            if track.track_id not in matched_track_ids and track.burst_active:
                self._finish_burst(track)

        self._prune_tracks()
        self._last_timestamp_s = float(timestamp_s)
        return self.get_feature_sets()

    def _prune_tracks(self) -> None:
        """Bound memory over very long sessions by keeping the most recent tracks."""
        if self.max_tracks is None or len(self._tracks) <= self.max_tracks:
            return
        keep = {
            id(track)
            for track in sorted(self._tracks, key=lambda track: track.last_seen_s)[-self.max_tracks:]
        }
        self._tracks = [track for track in self._tracks if id(track) in keep]

    def get_feature_sets(self) -> list[FeatureSet]:
        """Return descriptive features for each known track, ordered by track id."""

        return [self._to_feature_set(track) for track in self._tracks]

    def clear(self) -> None:
        """Discard all passive tracking history."""

        self._tracks.clear()
        self._next_track_id = 1
        self._last_timestamp_s = None
        self._frequency_span_hz = None

    def _match_track(
        self, detection: DetectedSignal, timestamp_s: float, used_track_ids: set[int]
    ) -> _Track | None:
        candidates: list[tuple[float, _Track]] = []
        for track in self._tracks:
            if track.track_id in used_track_ids:
                continue
            if timestamp_s - track.last_seen_s > self.max_track_gap_s:
                continue
            distance_hz = abs(detection.center_frequency_hz - track.centers_hz[-1])
            tolerance_hz = self.association_tolerance_hz
            if tolerance_hz is None:
                tolerance_hz = max(detection.bandwidth_hz, track.bandwidths_hz[-1])
            if distance_hz <= tolerance_hz:
                candidates.append((distance_hz, track))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def _new_track(self, detection: DetectedSignal, timestamp_s: float) -> _Track:
        track = _Track(
            track_id=self._next_track_id,
            first_seen_s=float(timestamp_s),
            last_seen_s=float(timestamp_s),
            current_burst_start_s=float(timestamp_s),
        )
        self._next_track_id += 1
        self._tracks.append(track)
        return track

    @staticmethod
    def _append_observation(
        track: _Track,
        detection: DetectedSignal,
        occupied_bandwidth_hz: float,
        timestamp_s: float,
    ) -> None:
        track.last_seen_s = float(timestamp_s)
        track.centers_hz.append(detection.center_frequency_hz)
        track.bandwidths_hz.append(detection.bandwidth_hz)
        track.peak_powers_db.append(detection.peak_power_db)
        track.occupied_bandwidths_hz.append(occupied_bandwidth_hz)

    def _start_burst(self, track: _Track, timestamp_s: float) -> None:
        if track.last_burst_end_s is not None:
            track.burst_intervals_s.append(max(0.0, timestamp_s - track.last_burst_end_s))
        track.burst_active = True
        track.current_burst_start_s = float(timestamp_s)

    def _finish_burst(self, track: _Track) -> None:
        if not track.burst_active:
            return
        burst_end_s = track.last_seen_s + self.frame_duration_s
        track.completed_burst_durations_s.append(burst_end_s - track.current_burst_start_s)
        track.last_burst_end_s = burst_end_s
        track.burst_active = False

    def _occupied_bandwidth_hz(
        self,
        frequencies: np.ndarray,
        power_db: np.ndarray,
        detection: DetectedSignal,
        noise_floor_db: float,
    ) -> float:
        """Integrate noise-subtracted region power to find occupied bin edges."""

        in_region = (frequencies >= detection.start_frequency_hz) & (
            frequencies <= detection.end_frequency_hz
        )
        region_frequencies = frequencies[in_region]
        region_power = np.maximum(
            10.0 ** (power_db[in_region] / 10.0) - 10.0 ** (noise_floor_db / 10.0), 0.0
        )
        total_power = float(np.sum(region_power))
        bin_width_hz = float(np.median(np.diff(frequencies)))
        if total_power <= 0.0 or region_frequencies.size == 0:
            return detection.bandwidth_hz

        cdf = np.cumsum(region_power) / total_power
        tail = (1.0 - self.occupied_power_percent) / 2.0
        lower = int(np.searchsorted(cdf, tail, side="left"))
        upper = min(int(np.searchsorted(cdf, 1.0 - tail, side="left")), region_frequencies.size - 1)
        return float(region_frequencies[upper] - region_frequencies[lower] + bin_width_hz)

    def _to_feature_set(self, track: _Track) -> FeatureSet:
        centers = np.asarray(track.centers_hz)
        steps = np.abs(np.diff(centers))
        burst_durations = list(track.completed_burst_durations_s)
        if track.burst_active:
            burst_durations.append(
                track.last_seen_s + self.frame_duration_s - track.current_burst_start_s
            )

        occupied_bandwidth_hz = float(np.mean(track.occupied_bandwidths_hz))
        # Spectral occupancy is the fraction of the current analysis span
        # occupied by this track's average occupied bandwidth.
        if self._frequency_span_hz is None or self._frequency_span_hz <= 0.0:
            spectral_occupancy_percent = 0.0
        else:
            spectral_occupancy_percent = 100.0 * occupied_bandwidth_hz / self._frequency_span_hz
        return FeatureSet(
            track_id=track.track_id,
            center_frequency_hz=float(np.mean(centers)),
            bandwidth_hz=float(np.mean(track.bandwidths_hz)),
            peak_power_db=float(np.max(track.peak_powers_db)),
            duration_s=track.last_seen_s + self.frame_duration_s - track.first_seen_s,
            burst_duration_s=float(np.mean(burst_durations)) if burst_durations else None,
            burst_interval_s=float(np.mean(track.burst_intervals_s)) if track.burst_intervals_s else None,
            frequency_stability_hz=float(np.std(centers)),
            frequency_movement_net_hz=float(centers[-1] - centers[0]),
            frequency_movement_mean_step_hz=float(np.mean(steps)) if steps.size else 0.0,
            occupied_bandwidth_hz=occupied_bandwidth_hz,
            spectral_occupancy_percent=spectral_occupancy_percent,
        )

    @staticmethod
    def _validate_spectrum(
        frequency_offsets_hz: np.ndarray, power_spectrum_db: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        frequencies = np.asarray(frequency_offsets_hz, dtype=np.float64)
        power_db = np.asarray(power_spectrum_db, dtype=np.float64)
        if frequencies.ndim != 1 or power_db.ndim != 1:
            raise ValueError("frequency_offsets_hz and power_spectrum_db must be one-dimensional.")
        if frequencies.size < 2 or frequencies.size != power_db.size:
            raise ValueError("spectrum inputs must have matching lengths of at least two.")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(power_db)):
            raise ValueError("spectrum values must be finite.")
        if not np.all(np.diff(frequencies) > 0.0):
            raise ValueError("frequency_offsets_hz must be strictly increasing.")
        return frequencies, power_db
