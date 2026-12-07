# HackRF Spectrum Analyzer & ML Classification Pipeline

A passive RF spectrum-analyzer desktop application and a reproducible machine-learning workflow for labelled IQ captures. It can process deterministic simulated signals or live receive-only samples from a HackRF, render spectrum and waterfall views, record labelled data, clean captures, and prepare session-aware training splits for spectrogram classification.

![Spectrum-analyzer desktop interface](deliverables/UI_preview.png)

> The application is receive-only. It does not transmit RF. Use it only where you are authorized to receive and analyze signals.

| Capability | What it provides |
|---|---|
| Live RF analysis | HackRF RX source using native `libhackrf` callbacks, plus a deterministic simulation mode |
| Desktop interface | PyQt6 spectrum, waterfall, tuning controls, detection results, recording controls, and receiver settings |
| Data collection | Labelled complex-IQ recording with JSON metadata and a JSONL manifest |
| Data quality | Capture auditing for invalid data, clipping, receiver artifacts, duplicates, and outliers |
| ML pipeline | Session-aware train/validation/test splitting, full-complex STFT features, compact VGG-style CNN training, and optional ONNX export |

## System overview

```mermaid
flowchart LR
    S["Simulation source"] --> IQ["IQFrame\ncomplex IQ + metadata"]
    H["HackRF RX source"] --> IQ
    IQ --> DSP["FFT, measurements,\ndetection and RF analysis"]
    DSP --> UI["PyQt6 spectrum +\nwaterfall desktop UI"]
    IQ --> CAP["Labelled IQ recording"]
    CAP --> CLEAN["Audit, clean and\norganize dataset"]
    CLEAN --> TRAIN["Session-aware split\nSTFT + VGG CNN"]
    TRAIN --> EXPORT["Keras model\noptional ONNX export"]
```

## Quick start

```powershell
python -m pip install -r requirements.txt
python main.py
```

Choose **Simulation** in the source selector to run without hardware. For live input, install HackRF host tools and `libhackrf`, connect a HackRF, then select **HackRF (RX)**. See the [HackRF setup guide](docs/HACKRF_INPUT.md) for the tested Windows workflow.

**Current desktop:** live HackRF RX plus an explicit Simulation selector. Each mode remembers its settings. Missing hardware reports an error and never silently substitutes synthetic data. The live display previews the newest USB block rather than accumulating delay; the default frame interval of `0` and average of `1` favor responsiveness. See [desktop controls](docs/HACKRF_DESKTOP.md) and [measured performance and limitations](docs/LIVE_PERFORMANCE.md).

## Capture a labelled IQ dataset

The desktop now includes a **DATA LABEL** field and a red **REC IQ** button.
Select HackRF, enter the true class label, and press the button once to record
until you press it again. The same open receiver feeds both the recorder and
the display, so a second process never competes for the HackRF. Each completed
window is saved immediately under `dataset/`.

The command-line recorder remains available for fixed-size capture jobs. Both
recorders write atomic NumPy `complex64` windows, per-capture JSON metadata and
a JSONL manifest:

```powershell
python tools/iq_dataset_capture.py `
  --label wifi `
  --frequency 2450000000 `
  --sample-rate 10000000 `
  --samples-per-capture 1048576 `
  --count 100
```

Each session remains entirely in one train/validation/test split to prevent
nearly identical windows leaking into evaluation. See
[dataset/README.md](dataset/README.md) for the storage layout, disk estimates
and collection guidance.

After stopping a GUI recording, press **CLEAN DATA** to audit and cluster the
recorded or unlabeled captures without modifying the raw IQ. The command-line
equivalent is:

```powershell
python tools/clean_iq_dataset.py --dataset dataset
```

The cleaner detects invalid files, clipping, receiver artifacts, exact
duplicates and statistical outliers. It uses robust scaling, PCA and k-means
to organize unlabeled examples into human-review groups. See
[dataset/README.md](dataset/README.md) for the generated manifests and the
training-time preprocessing recipe.
The reasoning, flowchart and interpretation of the current 633-capture audit
are in [docs/DATA_CLEANING_PIPELINE.md](docs/DATA_CLEANING_PIPELINE.md).
The seven-band class IDs, per-band manifests and RF/baseband limitation are
documented in [docs/BAND_CLASSIFICATION.md](docs/BAND_CLASSIFICATION.md).
The session-safe local and Google Colab training workflow is documented in
[docs/TRAINING_PIPELINE.md](docs/TRAINING_PIPELINE.md), with a ready notebook at
[`notebooks/RF_IQ_Training_Colab.ipynb`](notebooks/RF_IQ_Training_Colab.ipynb).
Without a connected HackRF, use the saved-IQ frequency scanner described in
[docs/OFFLINE_IQ_ANALYSIS.md](docs/OFFLINE_IQ_ANALYSIS.md) to inspect past
captures and export candidate RF frequencies.

A laptop-based foundation for a **passive** RF spectrum analyzer with both a
synthetic IQ source and a receive-only HackRF source. The hardware path only receives samples. It does not transmit RF.

## Requirements

- Python 3.11 or newer
- NumPy and SciPy for DSP
- PyQt6 and pyqtgraph for the real-time user interface
- For live RF: HackRF host tools/libhackrf (the tested Windows setup uses RadioConda)

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Launch the real-time analyzer:

```powershell
python main.py
```

Run tests:

```powershell
python -m pytest
```

Run the end-to-end passive simulated pipeline for three seconds of simulated
RF time (it processes as fast as the laptop permits and prints timing):

```powershell
python tests/integration_pipeline.py --duration-seconds 3
```

## Architecture

```
SimulationSource ─┐
                   ├─> DataSource/IQFrame ─> FFT ─> measurements ─> detection
HackRFSource ──────┘                                      │
                                                          ├─> RF analysis
                                                          └─> spectrum/waterfall GUI
```

`engines/data_source.py` defines the stable `DataSource` contract. Every source
returns an `IQFrame`, which contains a NumPy array of complex IQ samples plus
the sample rate and center frequency. `SimulationSource` generates deterministic
synthetic RF. `HackRFSource` uses native libhackrf RX callbacks to feed real
CS8 I/Q samples into the exact same DSP pipeline.

The GUI displays a single latest-result mailbox with a 16 ms GUI polling timer and a worker target of up to 60 updates/s. Revision numbers prevent older worker snapshots from undoing new settings. The GUI does not perform DSP. Its `ProcessingWorker` runs the source → FFT →
measurement → detection → RF-analysis pipeline in a background Qt thread and
emits a `ProcessingResult` snapshot. The spectrum and waterfall views render
only those real results.

The GUI source selector switches between Simulation and HackRF (RX). Hardware
configuration changes rebuild the source and dependent DSP state, clearing stale
detections and waterfall rows. The native HackRF backend clamps the sample rate
to the device's supported 2–20 MS/s RX range and reports the actual rate through
`IQFrame`.

## Layout

- `config/`: small, typed application settings.
- `engines/`: source interface, simulator, and passive DSP modules.
- `gui/`: PyQt6 controls, background pipeline worker, and pyqtgraph views.
- `tests/`: unit, GUI-boundary, and command-line integration checks.
- `main.py`: launches the spectrum-analyzer desktop application.


## Live HackRF input

This project supports a receive-only HackRF source through native libhackrf.
See `docs/HACKRF_INPUT.md`. With RadioConda installed at `C:\RadioConda`, run
`C:\RadioConda\python.exe tools\hackrf_diagnostic.py` before selecting
**HackRF (RX)** in the GUI.

## Review and learning materials

- [Review findings and verification](deliverables/PROJECT_REVIEW.md)
- [Learning guide, formulas, exercises and answers](deliverables/LEARNING_GUIDE.md)
- [Architecture and control flowcharts](deliverables/FLOWCHARTS.md)
- [Standalone architecture diagram](deliverables/System_flowchart.svg)
- [PowerPoint explanation](deliverables/RF_Spectrum_Lab.pptx)
- [Updated interface preview](deliverables/UI_preview.png)

The interface uses a scrollable receiver sidebar and a full-width results area.
Start, Stop and Reset stay above the receiver settings. The How it works tab explains the display.
Target Δf controls FFT bin spacing, not calibrated instrument RBW. Power is relative, not dBm.
For live RX, prefer at least 8 MS/s for analog filtering. See the hardware guide for details.

Verification covers simulation and a mocked libhackrf backend. This review did not validate a physical device.
