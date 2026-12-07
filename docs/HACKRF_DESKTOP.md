# HackRF and simulation desktop

Run `python main.py`. Select **HackRF · live RX** or **Simulation · synthetic** in
SOURCE. The selector preserves separate configurations, closes the previous source
and clears its displayed history. It also starts the selected mode when stopped.
There is no automatic synthetic fallback on hardware failure.

Simulation uses the deterministic tone/burst presets. Hardware gain controls are
disabled in simulation. Live presets retain the hardware tuning behavior below.

## Reference layout and controls

- Horizontal band buttons and receiver controls, cyan live spectrum, yellow
  peak hold, pink peak-frequency line, and blue/cyan rolling waterfall.
- Right side shows actual measurements, candidate energy regions, and RF
  features. Empty fields stay empty until IQ is received. Labels do not claim
  packet decoding, local protocol occupancy, or transmitter classification.
- Band buttons select centers of 433.920, 868.300, 915, 1240, 2450, 5200, and
  5800 MHz. Each selects a 10 MS/s capture and 4096-point FFT, with no synthetic
  signal definitions. Gain stages, averaging, frame interval, and history length
  are preserved. Hold, peak hold, and the RF amplifier reset off on a band change.
- Frequency is manually tunable. Sampled span is constrained to 8–20 MHz;
  there is no 100 MHz sweep or stitching in this version. The analog filter also
  rolls off toward the sampled band edges. Target Δf selects a power-of-two FFT;
  the actual bin spacing Fs/N is displayed.
- LNA is 0–40 dB in 8 dB steps; VGA is 0–62 dB in 2 dB steps. AMP controls the
  receive RF amplifier independently. It is off at startup. No software gain is
  substituted for the hardware controls. No antenna bias or TX calls are added.
- Channel power integrates a selectable width around the measured live peak.
  All power is relative to normalized CS8 IQ; it is not calibrated dBm. Actual
  FFT window bandwidth is wider than Δf; the existing measurement engine corrects
  integrated channel power for the selected window.
- Frame interval is processing pacing, not packet decoding or a sweep dwell.
  At high sample rates the display samples a subset of received time. Dropped
  samples are reported. Preview gaps reset feature timing; waterfall and peak-hold
  history remain visible. Retuning and Reset clear all history.
- Hold freezes the display; resume discards queued old IQ. Reset clears all
  accumulated state. Stop closes RX; Start retries opening the device.

## Corrections and validation

Simulation requires explicit selection. Hardware mode rejects synthetic signal definitions. Gain-stage changes
rebuild RX state. Old revision results are discarded before publication as well
as before rendering. Retuning rebuilds averaging, measurements, detections,
feature histories, and waterfall. A failed pipeline build closes its open source.
The live trace remains visible when peak hold is enabled. The waterfall uses
a stable -110 to -20 relative dB color range rather than recoloring old history.

Tests cover every band, 2.4 → 915 → 2.4 switching, no-device errors, native
gain API calls, window/span controls, state reset, Hold resume, worker shutdown,
and rendering using a mocked RX boundary. These checks cannot establish physical
USB reliability, antenna performance, or RF calibration. Use
`python tools/hackrf_diagnostic.py --frequency 2450000000 --sample-rate 10000000`
to test a connected receiver. Set `HACKRF_LIBHACKRF` to the full DLL path if needed;
the existing loader also checks RadioConda at `C:\RadioConda`.

Hardware references: [HackRF specifications](https://hackrf.readthedocs.io/en/latest/hackrf_one.html),
[sample rate and filtering](https://hackrf.readthedocs.io/en/latest/sampling_rate.html),
[native receive API and gain limits](https://github.com/greatscottgadgets/hackrf/blob/main/host/libhackrf/src/hackrf.h).

## Responsive preview

The desktop uses the last FFT-sized segment of the latest delivered USB block.
It never drains an old block one FFT at a time. The worker limits preview work to
about 60 updates/s, and the GUI polls every 16 ms. Actual FPS depends on settings
and the host. Default frame interval is 0 and averaging is 1. More averaging
smooths time-varying spectra and intentionally makes changes less immediate.

Waterfall display rows max-pool up to 1024 columns, preserving strong narrow
peaks while reducing image copy/render work. Numerical measurements and the live
spectrum retain the full FFT. Detailed tables refresh at most five times per
second while the spectrum and waterfall update together from one snapshot.

The header shows actual display update FPS and the age since the USB callback
reached Python. This is not calibrated antenna-to-screen latency. RF features
reset across skipped sample intervals, so burst durations do not describe
continuous live coverage. See LIVE_PERFORMANCE.md for measurements.
