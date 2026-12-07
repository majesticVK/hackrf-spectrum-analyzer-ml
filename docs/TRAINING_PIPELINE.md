# Training pipeline for the recorded HackRF dataset

## Current readiness

The latest cleaning run `20260919T121044Z` contains 7,272 accepted captures.
Sessions with fewer than 100 accepted captures are excluded from supervised
splitting, so short GUI checks cannot be mistaken for independent experiments:

| Band class | Captures | Independent sessions |
|---|---:|---:|
| 915 MHz | 511 | 1 |
| 1.2 GHz | 1,525 | 3 useful, 2 short tests |
| 2.4 GHz | 1,774 | 3 useful, 2 short tests |
| 5.2 GHz | 1,943 | 3 useful, 2 short tests |
| 5.8 GHz | 1,519 | 3 useful, 2 short tests |

This is enough to test preprocessing and storage, but it is not yet enough for
a defensible supervised evaluation. A folder with hundreds of adjacent windows
is one recording session, not hundreds of independent experiments. Splitting
adjacent windows between train and test teaches the model the session's noise,
gain and receiver artifacts and produces optimistic accuracy.

Collect at least two additional sessions containing 100 or more accepted
captures for 915 MHz. The other four populated bands meet the hard three-session
minimum: one train, one validation and one test. Ten or more sessions per class
is the recommended target.

## Why this project uses its own adapter

The referenced `rf-signal-intelligence` repository is a useful architecture
and deployment reference. Its canonical NoisyDroneRFv2 workflow expects local
`.pt` examples with seven device/noise classes and filename-encoded SNR. This
project records NumPy `.npy` IQ plus JSON/JSONL metadata and uses GUI bands or
locally verified signal labels. The formats and label semantics are therefore
not directly interchangeable.

The local trainer adopts the relevant model idea: a full-complex STFT uses real
and imaginary FFT values as two image channels, followed by a compact VGG-style
CNN. It reads the cleaned manifest directly and can later export a Keras model
to ONNX for Jetson deployment.

## End-to-end flow

```mermaid
flowchart TD
    A[Record several independent sessions per class] --> B[CLEAN DATA]
    B --> C[Rebuild/verify accepted manifest]
    C --> D{Training task}
    D -->|Band| E[band_name becomes target]
    D -->|Signal/device| F[Fill dataset/session_labels.json]
    E --> G[Session-level stratified split]
    F --> G
    G --> H[Random 131072-sample training crops]
    H --> I[DC removal and RMS normalization]
    I --> J[Full-complex STFT: real + imaginary channels]
    J --> K[Compact VGG CNN]
    K --> L[Validation early stopping]
    L --> M[Held-out test confusion matrix]
    M --> N[Keras model]
    N --> O[ONNX / TensorRT for Jetson]
```

## Local preparation

If recording folders were manually renamed, rebuild paths first:

```powershell
python tools/rebuild_dataset_manifest.py --dataset dataset
```

Run cleaning from the GUI or terminal:

```powershell
python tools/clean_iq_dataset.py --dataset dataset --rebuild-manifest
```

For band classification:

```powershell
python tools/prepare_training_manifest.py --dataset dataset --task band
```

To deliberately omit a captured band, pass its exact taxonomy label. For the
current four-band experiment without 915 MHz:

```powershell
python tools/prepare_training_manifest.py --dataset dataset --task band --exclude-label "915 MHz"
```

The command deliberately stops if any class has fewer than three useful
sessions. By default, a useful session contains at least 100 accepted captures;
override this only for a deliberate small experiment with
`--minimum-captures-per-session`.
After enough sessions exist, it creates `dataset/training/<timestamp>/` with a
supervised manifest, stable class IDs and a split report.

For signal/device classification, first generate and fill the label template:

```powershell
python tools/prepare_training_manifest.py --dataset dataset --task signal
notepad dataset\session_labels.json
python tools/prepare_training_manifest.py --dataset dataset --task signal
```

## Google Colab

1. Copy the project folder, including `dataset/captures`, to Google Drive.
2. In Colab choose **Runtime → Change runtime type → T4 GPU** or another GPU.
3. Open `notebooks/RF_IQ_Training_Colab.ipynb`.
4. Set `DRIVE_PROJECT` to the copied Drive folder.
5. Run cells from top to bottom.

The notebook copies the project from Drive to Colab's local SSD before
training. Reading thousands of random windows directly from mounted Drive is
much slower. The final models and reports are copied back to Drive.

For a quick pipeline smoke test after valid splits exist, set
`MAX_PER_CLASS_SPLIT = 40` and `EPOCHS = 3`. Remove that limit for the real run.

## Model outputs

The trainer writes:

- `best.keras`: checkpoint with best validation accuracy;
- `final.keras`: final restored model;
- `history.csv`: epoch loss and accuracy;
- `evaluation.json`: held-out accuracy, parameters and confusion matrix;
- `labels.json`: output-index mapping;
- optional `model.onnx`: deployment export.

Do not quote test accuracy until every class has independent test sessions and
the session leakage check passes.
