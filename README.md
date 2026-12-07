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

## End-to-end workflow

The desktop analyzer and the training workflow use the same IQ representation: a complex sample stream with its sample rate and center frequency. Recording metadata stays attached to each capture so training can be evaluated by independent recording session rather than by nearly identical adjacent windows.

```mermaid
flowchart TD
    A["HackRF RX or simulation"] --> B["Complex IQ frames"]
    B --> C["Window + Hann window + FFT"]
    C --> D["Power spectrum, measurements\nand detected RF regions"]
    D --> E["Spectrum and waterfall UI"]
    B --> F["Record verified label,\nfrequency, sample rate and session ID"]
    F --> G["Raw IQ + JSON metadata\n+ JSONL manifest"]
    G --> H["Quality audit\ninvalid data, clipping, duplicates, outliers"]
    H --> I["Accepted session-aware manifest"]
    I --> J["Train / validation / test\nsplit by session"]
    J --> K["Random Forest on engineered features"]
    J --> L["Optional STFT + VGG CNN"]
    K --> M["feature_model.json\nfor lightweight live inference"]
    L --> N["Keras / optional ONNX model"]
    M --> O["Live classification display"]
    N --> O
```

## Signal-classification pipeline

The repository supports two complementary learning paths. The feature-based Random Forest is the practical default for a modest local dataset: it trains quickly on CPU and uses interpretable, power-invariant signal-shape features. The CNN path uses full-complex STFT features when enough independently captured sessions are available.

```mermaid
flowchart LR
    IQ["Verified labelled IQ capture"] --> PRE["Validate and clean\nDC / clipping / duplicate checks"]
    PRE --> SPLIT["Keep each session in exactly\none split to prevent leakage"]
    SPLIT --> FEAT["10 engineered features\nfrom IQ and FFT"]
    FEAT --> RF["Balanced-bootstrap\nRandom Forest"]
    RF --> JSON["Portable JSON forest\nNumpy-only live inference"]
    SPLIT --> STFT["Complex STFT\nreal + imaginary channels"]
    STFT --> CNN["Compact VGG-style CNN"]
    CNN --> KERAS["Keras model\noptional ONNX export"]
    JSON --> REPORT["Per-class recall, confusion matrix\nand held-out test report"]
    KERAS --> REPORT
```

### Random Forest feature set

The Random Forest trains on the following descriptors: occupied 99% bandwidth, spectral flatness, spectral entropy, spectral centroid, peak-to-RMS ratio, envelope variation, I/Q correlation, zero-sample fraction, DC ratio, and I/Q imbalance. Absolute receive power is intentionally omitted from the default model because it can cause a classifier to memorize antenna distance, gain, or recording session instead of waveform shape.

For an IQ window \(x[n]\), the main signal-processing quantities are:

$$
X[k] = \sum_{n=0}^{N-1} x[n]w[n]e^{-j2\pi kn/N},\qquad P[k] = |X[k]|^2
$$

where \(w[n]\) is the Hann window. The normalized spectrum is \(p[k] = P[k] / \sum_k P[k]\). From it, the feature extractor derives the spectral centroid \(C\) and normalized spectral entropy \(H\):

$$
C = \sum_k f_kp[k],\qquad H = -\frac{\sum_k p[k]\log_2 p[k]}{\log_2 N}
$$

$$
F = \frac{G}{A},\qquad R = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1}|x[n]|^2}
$$

Here \(F\) is spectral flatness, \(G\) is the geometric mean of \(P[k]\), \(A\) is its arithmetic mean, and \(R\) is RMS. The occupied bandwidth is the span between the 0.5% and 99.5% cumulative-power points. Each tree chooses a threshold that reduces Gini impurity, and the forest averages the class probabilities returned by all trees:

$$
G = 1 - \sum_c p_c^2,\qquad
\hat{p}(c\mid z) = \frac{1}{T}\sum_{t=1}^{T}\hat{p}_t(c\mid z)
$$

This is a useful baseline for improving generalization, but an apparent high score is not meaningful unless the held-out recordings come from sessions that were never used for training.

### Train the feature classifier

After collecting verified labels and preparing a session-safe manifest, train the portable Random Forest model:

```powershell
python tools/prepare_training_manifest.py --dataset dataset --task signal
python training/train_feature_classifier.py `
  --manifest dataset/training/<timestamp>/manifest.jsonl `
  --output models/feature_rf
```

The trainer writes `feature_model.json`, class labels, feature importance, a confusion matrix, per-class recall, and held-out test metrics. The model is deliberately stored as JSON so the live desktop can run inference with NumPy and does not require TensorFlow.

## 2.4 GHz classification status

| Signal family | Intended label | Current status |
|---|---|---|
| Wi-Fi at 2.4 GHz | `wifi_2g4` | A target class when captures have verified ground truth |
| Cellular / 4G | `4g` | A target class only when the capture label is verified |
| Bluetooth | `bluetooth` | Collected as a separate fine-grained class, but needs more independent sessions |
| RC-drone control | `rc_drone` | Collected as a separate fine-grained class, but needs more independent sessions |
| Bluetooth + RC drone | `2.4 GHz hopper` | The responsible reporting group when both labels are present |

Bluetooth and RC-drone controllers can both use frequency-hopping behavior in the same 2.4 GHz spectrum. Separating them reliably is still an open problem in this project. Until a sufficiently varied, independently captured dataset demonstrates strong per-class recall, the application groups them as **2.4 GHz hopper** instead of turning a weak fine-grained prediction into a misleading drone alert. No final accuracy value is claimed in this repository.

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
