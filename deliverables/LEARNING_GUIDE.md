# RF Spectrum Lab: learning guide

This project turns complex IQ samples into a spectrum, measurements, candidate regions, tracked features and a waterfall. Start with simulation. It supplies known signals, so you can compare the display with predictable answers.

## 1. File map

| File or folder | Responsibility |
|---|---|
| main.py | Creates QApplication, applies the theme and opens MainWindow. |
| config/receiver_config.py | Immutable receiver configuration and FFT-size selection. |
| config/band_presets.py | Seven complete synthetic receiver scenarios. |
| config/settings.py | Small source-level settings objects used by simulation. |
| engines/data_source.py | DataSource protocol and IQFrame metadata contract. |
| engines/iq_generator.py | Gaussian noise, complex tones, filtered envelopes and timed bursts. |
| engines/simulation_source.py | Adapts the generator, applies gain and optional I/Q clipping. |
| engines/hackrf_source.py | Loads libhackrf, configures RX, converts signed bytes, buffers samples and tracks application queue gaps. |
| engines/fft_engine.py | Window, FFT, frequency centering, power normalization and linear averaging. |
| engines/measurement_engine.py | Peak, median floor, contrast, 99% occupied bandwidth and channel power. |
| engines/detection_engine.py | Groups contiguous bins above a noise-relative threshold. |
| engines/rf_analysis_engine.py | Associates candidate regions and summarizes their histories. |
| engines/waterfall_engine.py | Stores recent spectra from oldest to newest. |
| gui/processing_worker.py | Runs the pipeline in a background thread and publishes versioned snapshots. |
| gui/control_panel.py | Converts input widgets and presets into receiver configurations. |
| gui/main_window.py | Polls the latest result, rejects stale revisions and updates the display. |
| gui/spectrum_view.py, waterfall_view.py | Render computed arrays without performing DSP. |
| gui/style.py | Common widget colors, spacing and focus states. |
| tools/hackrf_diagnostic.py | Optional native RX diagnostic for the first available device. |
| tests/ | Unit, mocked hardware, Qt boundary, regression and integration checks. |

## 2. IQ without the mystery

Each sample is x[n] = I[n] + jQ[n]. I and Q retain two components of a rotating signal. A complex tone is A exp(j 2π f_offset n/Fs). A positive offset rotates one way and a negative offset rotates the other way.

The samples describe offsets around the receiver center, not the full RF carrier. A receiver centered at 915 MHz with a +20 kHz tone displays that tone at 915.020 MHz. Retuning the simulation moves its synthetic signals with the center because it retains their offsets. A physical transmitter does not follow the receiver in this way.

## 3. Sampling and resolution

| Quantity | Formula | Default 915 MHz example |
|---|---|---|
| Sample rate | Fs | 256,000 complex samples/s |
| FFT length | N | 4,096 samples |
| FFT spacing | Δf = Fs/N | 62.5 Hz |
| Capture duration | T = N/Fs | 0.016 s = 16 ms |
| Baseband offsets | -Fs/2 through Fs/2 - Δf | -128,000 through +127,937.5 Hz |
| Absolute frequency | center + offset | +20,000 Hz becomes 915.020 MHz |

The UI selects a power-of-two N between 256 and 16,384. A target spacing is a request, and the actual spacing may differ. A Hann window has an ENBW of about 1.5 bins for large N, so bin spacing and window bandwidth are not identical.

Doubling N at fixed Fs halves spacing but doubles the time represented by a frame. Doubling Fs at fixed N widens the observed span and doubles bin spacing. This application does not implement sweeping or digital decimation.

## 4. FFT and power

The engine multiplies a frame by window w[n], computes the complex FFT, applies fftshift and normalizes each squared magnitude by sum(w)². That normalization makes a bin-centered unit-amplitude complex tone read approximately 0 dB.

Linear bin power: P[k] = abs(FFT(xw)[k])² / sum(w)².

Displayed power: 10 log10(max(P[k], a tiny positive floor)).

The engine averages linear powers across recent frames before converting to dB. It does not average logarithms. For a bin-centered tone of amplitude 0.5, expected peak power is 20 log10(0.5) = -6.0206 dB.

Channel integration needs the window correction:

ENBW_bins = N × sum(w²) / sum(w)².

P_channel = sum(selected P[k]) / ENBW_bins.

The result includes noise. It is relative to the normalized amplitude reference, not calibrated dBm. The GUI worker passes this correction to MeasurementEngine. Code calling MeasurementEngine directly must supply enbw_bins when using a coherent-gain spectrum.

## 5. Measurements versus candidates

- **Peak:** largest spectrum bin, even when the frame contains only noise.
- **Noise floor:** median bin value. Broad occupied spectra can bias this estimate.
- **Peak / floor:** peak dB minus median dB when the 10 dB measurement gate passes. The internal field remains named snr_db for compatibility. This is not integrated signal-to-noise ratio.
- **Whole-span 99% bandwidth:** subtract median noise in linear power, then keep the central cumulative interval from 0.5% to 99.5%. Several separated signals can make this bandwidth large.
- **Channel power:** integrate the operator's channel width around the strongest peak, including noise, using ENBW correction.
- **Candidate:** contiguous bins at least 20 dB above median floor, at least two bins wide in the GUI pipeline. One energy region does not establish transmitter identity.

## 6. Tracking and waterfall

RFAnalysisEngine groups nearby candidates using a frequency tolerance. It estimates average center and width, peak power, elapsed duration, burst on-time and silent intervals, frequency spread and movement. Spectral occupancy is a bandwidth fraction, not a temporal duty cycle.

Tracks can be historical. Crossings and threshold fragmentation can cause association mistakes. Per-frame lists grow over time, so long-session statistics and retention deserve future work.

The waterfall stores one spectrum per row. Frequency is horizontal, frame history vertical, and color represents relative power. The newest row appears at the bottom. Adaptive color limits use the 5th and 99th percentiles, so the same color can represent different powers in different histories.

## 7. How the threads cooperate

The GUI sends a complete immutable configuration. The worker increments a revision for each update. Source or FFT changes rebuild the source and dependent state. After hardware normalization, the worker persists the effective configuration only if no newer request has arrived.

Each result contains its revision. MainWindow polls a single latest-result mailbox every 50 ms and rejects mismatched revisions. This makes the UI update rate at most 20 Hz while the worker may process more frames. The FPS label reports worker throughput.

Hold pauses reads/processing. Peak hold affects the plotted trace only. Reset invalidates old snapshots and restarts the pipeline. Stop sets an event. Closing waits asynchronously for the thread to finish, rather than destroying a running thread.

## 8. Live HackRF path

libhackrf supplies interleaved signed 8-bit I/Q bytes. The source divides each component by 128 and forms complex64 samples. A bounded callback queue decouples USB delivery from FFT reads.

Supported rates in this backend are 2–20 MS/s. Official HackRF guidance recommends at least 8 MS/s for better analog filtering. Requests outside the range are clamped. RX gain is split across LNA and VGA settings, quantized to supported steps, with the RF amplifier disabled.

When the application discards queued blocks, it counts them. Sample indices preserve timing across those gaps. If an FFT frame would cross a detected gap, the source discards the partial frame. The worker clears averaging, tracks, peak hold and waterfall on the next discontinuous frame. Losses before the host callback remain outside this accounting.

## 9. Guided labs

### Lab A: frequency and amplitude

Launch `python main.py`, select Simulation and the 915 MHz preset. Look for the continuous +20 kHz tone at 915.020 MHz. Its amplitude is 0.35, so its expected peak is approximately 20 log10(0.35) = -9.12 dB. A second -42 kHz burst is intermittent.

### Lab B: resolution tradeoff

Keep the 256 kHz span and change Target Δf from 0.0625 kHz to 0.125 kHz. The FFT should change from 4096 to 2048. Record actual spacing and capture duration: 125 Hz and 8 ms. Explain why shorter captures improve time localization but reduce frequency detail.

### Lab C: gain

In simulation, increase gain by 6 dB with clipping disabled. Peak and noise floor should both rise by roughly 6 dB. Their difference should stay approximately constant. This shows why gain alone does not create a better input SNR.

### Lab D: averaging and bursts

Compare Average = 1 with Average = 8 on the 915 MHz scenario. Noise varies less with more averaging. Burst transitions persist across more output frames. Track duration need not match a precise RF burst edge.

### Lab E: display state

Enable Peak trace, wait for a burst and then watch it disappear in the waterfall. The peak-held curve can retain it while live measurements change. Enable Hold and confirm the display freezes. Press Reset and then release Hold to start a new history.

### Lab F: recovery and tests

Run `python -m pytest -q`. Inspect test_review_regressions.py for the stale-result, power correction and capture-gap examples. An optional hardware lab starts with `python tools/hackrf_diagnostic.py --help`, then an RX diagnostic only when the proper hardware and library are available.

## 10. Quiz with answers

1. **Fs = 2 MHz, N = 8192: what is Δf?** 244.140625 Hz.
2. **How long is that frame?** 4.096 ms.
3. **Center = 433.920 MHz, offset = -45 kHz: absolute frequency?** 433.875 MHz.
4. **Why apply fftshift?** To order negative offsets, DC and positive offsets for plotting.
5. **Why not average dB directly?** Logarithms distort arithmetic power averages.
6. **Does a candidate reveal device identity?** No. It only marks above-threshold energy.
7. **Why can old GUI results be harmful?** They can restore obsolete controls and show the wrong band's history.
8. **Why divide channel power by ENBW in bins?** Coherent-gain normalization broadens integrated tone energy according to the window.
9. **Why is process time not latency?** It omits time waiting in the source queue before a read.
10. **Why reset tracks after a gap?** Missing samples cannot support a claim of continuous burst observation.

## Glossary

ADC: analog-to-digital converter. Baseband: offsets around the tuned center. Bin: one frequency interval of an FFT. CS8: signed 8-bit complex sample representation. DSP: digital signal processing. ENBW: equivalent noise bandwidth. FFT: fast Fourier transform. IQ: in-phase and quadrature samples. LNA/VGA: receiver gain stages. Nyquist range: the distinct complex-IQ offsets representable at a sample rate. RX: receive. Window: frame taper that changes leakage and bandwidth.

## Reading order and references

Read FLOWCHARTS.md first, follow this guide, then use RF_Spectrum_Lab.pptx for teaching. PROJECT_REVIEW.md records corrections and remaining limitations.

External references: [HackRF specifications](https://hackrf.readthedocs.io/en/stable/hackrf_one.html), [HackRF filtering guidance](https://hackrf.readthedocs.io/en/stable/sampling_rate.html), [SciPy spectral scaling](https://scipy.github.io/devdocs/reference/generated/scipy.signal.periodogram.html). Project-specific values come from the source files named above.
