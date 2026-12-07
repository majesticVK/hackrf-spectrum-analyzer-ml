# Project review: RF Spectrum Lab

Review date: 14 September 2026. Scope: all Python source in config/, engines/, gui/, tools/ and tests/, main.py, requirements.txt, README and both existing documentation files. Generated Python caches were inventoried rather than treated as source. No Git history was present in this folder.

## Main findings and changes

| Priority | Mistake and consequence | Change | Evidence |
|---|---|---|---|
| High | Old queued ProcessingResult objects could reset controls after a newer user edit. Clearing plots alone did not prevent stale results from returning. | Versioned configuration and reset requests. GUI rejects results from older revisions. | test_old_snapshot_cannot_revert_new_controls |
| High | The effective HackRF configuration existed only in the rebuild iteration. Later iterations read the original requested configuration, so metadata and displayed settings could disagree with the active FFT. | Persist effective rate and quantized gain under the lock only if no newer request superseded the rebuild. Recalculate FFT length using the effective rate. | test_hardware_effective_config_persists_across_frames |
| High | closeEvent waited 1 second then accepted the close, although a HackRF read could wait 2 seconds. A running QThread could outlive its window. | Defer closing until worker.finished and keep the Qt event loop responsive. | test_close_waits_for_worker_without_destroying_running_thread |
| High | RX queue overflow silently discarded old blocks. read_samples could combine samples on opposite sides of a gap, and analysis treated the result as continuous time. | Track callback sample positions, count dropped blocks, discard partial frames at a gap, reset dependent history and use sample-position timestamps. | Native mock overflow and gap regression tests |
| Medium | Coherent-gain normalization preserves tone peaks, but directly summing Hann bins overstates integrated power by about 1.76 dB for a long Hann window. | Add FFT ENBW in bins and divide channel sums by ENBW. Peak normalization remains unchanged. | Known 0.5-amplitude tone returns -6.0206 dB channel power with four window types |
| Medium | The GUI queued a full waterfall snapshot per worker signal. A slow GUI could retain large obsolete arrays. | GUI polls a single latest-result mailbox every 50 ms. DSP still processes each frame. | Mailbox regression and GUI checks |
| Medium | A requested sample rate was passed as hardware filter bandwidth even after rate clamping. | Use the backend's default filter selection for the actual rate. | Code review and mocked pipeline construction |
| Medium | Three existing tests expected six pipeline return values after the implementation added a seventh effective configuration. | Update the tests to consume and verify the effective configuration. | Baseline: 3 failed, 46 passed. Updated suite: 60 passed. |
| Medium | The waterfall used bin centers as image edges and displayed chronological rows with the newest at the top despite its documented orientation. | Extend the rectangle by half a bin at each side and invert the history axis. | GUI array test and rendered UI inspection |
| Medium | Fixed three-column layout squeezed a 12-column RF table and clipped controls on laptop displays. | Scrollable receiver sidebar, prominent run controls, resizable plots and full-width tabbed results. | Offscreen rendered checks at 1280×820, 1024×768 and 900×620 |
| Medium | Labels implied calibrated power, SNR and latency. Tables showed relative offsets under an ambiguous Center heading. | Relative power labels, Peak / floor, Process time, whole-span bandwidth label and absolute MHz in tables. Peak-hold legend identifies the displayed trace. | UI review |
| Medium | Unstyled source selector, no clear error recovery, redundant active Start button. | Consistent focus/disabled styles, source description, nonmodal error banner, lifecycle-aware buttons and in-app guide. | Rendered UI and Qt boundary checks |
| Medium | NaN settings could pass positive-number checks, and a two-point Hann FFT divides by zero. | Reject nonfinite receiver values and zero-coherent-gain windows. Clamp FFT exponent before constructing the power of two. | Parameterized validation tests |
| Medium | Direct execution of tools/hackrf_diagnostic.py could not import engines from the documented command. | Add the project root to sys.path for direct script execution. Clarify that its probe finds the first device only. | python tools/hackrf_diagnostic.py --help |
| Low | README had a broken introductory sentence and documentation implied current hardware validation. | Correct text, document the mailbox, learning assets and evidence boundaries. Add cache/build exclusions. | Documentation review |

## Remaining issues and limits

These are deliberately visible follow-up items, not claims of completed fixes:

1. **Long-session tracking cost:** rf_analysis_engine.py retains all tracks and appends per-frame history lists, then recomputes statistics. Memory and processing time can grow in long uninterrupted sessions. Use Reset for teaching sessions. Production work should use online statistics and a clear track-retention policy.
2. **No RF calibration:** relative power is not antenna-input dBm. Cable loss, frequency response, ADC saturation and noise figure need real measurements. No calibration reference is available in the repository.
3. **Detector assumptions:** a median floor assumes strong energy fills less than half the span. Close signals may merge. The measurement gate uses 10 dB while candidates use 20 dB and at least two bins, so a peak can have a contrast measurement without a candidate row.
4. **Tracking ambiguity:** nearest-frequency association is descriptive and can switch identity when candidates cross or fragment. Averaging and FFT frame duration blur burst edges. Historical tracks remain visible and are not proof of current activity.
5. **Live throughput:** frame-interval throttling can consume IQ slower than hardware produces it. Dropped blocks are now explicit, but this is not continuous recording. Callback counters cannot reveal losses before the host callback. No digital decimator or sweep acquisition exists.
6. **Native portability:** DLL discovery primarily targets Windows/RadioConda. On some Unix systems find_library returns a loader name that is not an existing local path, which this resolver rejects. Supply a full library path. Multi-device selection is absent.
7. **Simulator scope:** positive bandwidth creates a first-order random envelope, not a standards-based RF waveform or exact occupied bandwidth. Reproducibility assumes the same block schedule. Presets describe synthetic environments only.
8. **Reproducibility and input hardening:** requirements use lower bounds instead of a tested lockfile. Advanced direct API combinations still deserve systematic finite/range validation beyond the user-facing configuration. There is no packaging/installer or CI definition.
9. **Calibration terminology:** actual Δf is FFT spacing. Instrument RBW and window ENBW are different. Whole-span occupied bandwidth can include several separated signals. The in-app labels and learning guide now make these distinctions.

## Verification performed

- Baseline: `python -m pytest -q` returned **3 failed, 46 passed**.
- After changes and added regressions: **60 passed**.
- `python tests/integration_pipeline.py --duration-seconds 3`: **188 blocks, 3.008 seconds of simulated RF time**, completed.
- `python tools/hackrf_diagnostic.py --help`: successful direct invocation.
- UI rendered from real simulation results with Qt offscreen at three window sizes. Explicit fonts were loaded in the rendering helper because the Windows offscreen backend did not discover system fonts automatically.
- No physical HackRF RX test, USB stress test, calibrated RF experiment, Windows desktop interaction test or long-duration soak test was performed.

## Technical references

The window correction follows the relationship between spectrum and density scaling in the [SciPy periodogram documentation](https://scipy.github.io/devdocs/reference/generated/scipy.signal.periodogram.html). ENBW in Hz equals Fs × sum(w²) / sum(w)². Divide by Fs/N to express it in bins.

Hardware limits and the preference for at least 8 MS/s come from [HackRF One specifications](https://hackrf.readthedocs.io/en/stable/hackrf_one.html) and [official sampling/filter guidance](https://hackrf.readthedocs.io/en/stable/sampling_rate.html). The supported range and recommended filtering conditions are separate facts.
