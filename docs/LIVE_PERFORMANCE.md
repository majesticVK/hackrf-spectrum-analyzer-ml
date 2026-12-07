# Live preview performance check

Date: 17 September 2026. Native RX successfully captured 16,384 samples at
8 MS/s. The GUI test then used real HackRF IQ at 2450 MHz, 10 MS/s, FFT 4096,
LNA 24 dB, VGA 16 dB, amplifier off, one-frame averaging and frame interval 0.

## Findings

The FIFO source had a hidden pending buffer: each 4096-sample read consumed
only a small portion of a USB block. Dropping queued blocks did not remove the
old samples already in that pending buffer. A controlled check of 35 reads,
25 ms apart, measured a median lag of **360.86 ms** and maximum **786.43 ms**
behind the latest callback sample index. The new latest-block reader measured
**0 ms of sample-index backlog** in that check. This does not mean zero latency.

## Measured GUI result

A Qt offscreen window using real live input, including a switch to simulation
and back, produced 495 live display updates across the live test phases:

- Median interval-derived live display rate: **56.3 updates/s**.
- Median callback-to-UI-handler completion age: **20.75 ms**.
- Median live DSP/read processing time: **3.18 ms**.
- Waterfall filled and retained its configured **160 rows**.
- Hardware to Simulation to Hardware switching completed without an error.

The host-age measurement excludes device and USB transfer time and does not
measure monitor scanout. Offscreen checks do not guarantee identical FPS in a
visible desktop session. These are short checks, not a long-term USB soak test.

## Changes

- Dedicated latest-block acquisition path avoids stale pending IQ and repeated frames.
- Deliberately skipped samples remain explicit in the UI.
- Gaps clear feature tracking, while visible preview waterfall history remains.
- Maximum 1024 waterfall columns through peak-preserving display pooling.
- Full-resolution FFT remains available for spectrum and measurements.
- Single measurement calculation per frame instead of two.
- Removed an unnecessary full waterfall copy.
- 16 ms GUI polling, approximately 60 Hz maximum preview work and 5 Hz table updates.
- Explicit input selection with separate per-mode settings and synthetic labels.
- Simulation is paced by at least its FFT capture duration, and starts with a fast preview configuration.

## Verification

**73 tests pass.** New tests cover latest-block reads ignoring an old pending
buffer, mode switching and hardware release, and waterfall continuity across
intentional preview gaps. Existing receive-error, gain and band-change checks
remain in place. This is a spectrum preview, not lossless recording or reliable
continuous burst-duration measurement.
