# IQ data cleaning and unlabeled review pipeline

## Purpose

The cleaner turns recorded IQ into an auditable training index without
modifying the raw signal. It removes only objectively unusable examples from
the accepted manifest. Ambiguous signals and rare behavior remain available
for human review.

It also attaches the stable GUI `band_name` and `band_class_id`, then emits a
separate accepted manifest for each populated band.

```mermaid
flowchart TD
    A[Raw NPY + JSON manifest] --> B{File and array valid?}
    B -- No --> R[Rejected manifest]
    B -- Yes --> C[Signal quality measurements]
    C --> D{Severe clipping or exact duplicate?}
    D -- Yes --> R
    D -- No --> E[Accepted manifest]
    E --> F[RF feature extraction]
    F --> G[Robust median/MAD scaling]
    G --> H[Robust anomaly score]
    H -- Outlier --> Q[Human review queue]
    H -- Typical --> I[PCA projection]
    I --> J[K-means candidate groups]
    J --> K[Silhouette model selection]
    K --> Q
    Q --> L[Human assigns verified class]
    L --> M[Train/validation/test loader]
    M --> N[DC removal + RMS normalization]
    N --> O[Two-channel float32 I/Q tensor]
```

## Why each step exists

1. **Raw data remains immutable.** Cleaning rules change as the project learns
   more about its receiver. Keeping the original IQ makes every decision
   reversible and allows a later pipeline to recover a capture.
2. **Structural validation runs before ML.** A model cannot learn useful RF
   behavior from a missing file, unexpected shape, non-complex array, NaN,
   infinity, incorrect sample count, or zero-energy capture.
3. **Clipping and duplicates receive deterministic decisions.** Severe ADC
   clipping distorts waveform and spectral features. Exact duplicates
   overweight one observation and can leak nearly identical content into
   evaluation.
4. **Receiver artifacts are review flags.** DC offset, I/Q imbalance, I/Q
   correlation, quantized zeros and a stream gap may be correctable or harmless
   for a particular model. The pipeline reports them instead of silently
   discarding data.
5. **Features are mostly scale-independent.** Spectral entropy, flatness,
   normalized occupied bandwidth, centroid, envelope variation and I/Q balance
   separate signal shapes without pretending relative HackRF amplitude is
   calibrated dBm.
6. **Robust scaling uses median and MAD.** A small number of strong emitters or
   clipped captures does not move these statistics as much as mean and standard
   deviation.
7. **PCA and k-means organize review.** PCA compresses correlated feature
   directions. K-means then proposes visually and statistically similar groups.
   Silhouette score selects the group count, while a minimum group-size rule
   prevents one unusual capture from becoming a misleading class.
8. **Cluster IDs remain untrusted.** Unsupervised learning can group by gain,
   session, noise floor, location or receiver artifact. Only a controlled RF
   experiment or a human with ground truth can convert a group into a class.
9. **Preprocessing happens in the loader.** Subtracting the complex mean removes
   receiver DC and RMS normalization reduces gain variation. Returning I and Q
   as two float32 channels matches common CNN input while avoiding another
   multi-gigabyte processed copy.

## Current dataset audit

Cleaning run `20260919T102153Z` analyzed 633 captures at 2.45 GHz:

| Outcome | Captures | Meaning |
|---|---:|---|
| Accepted | 632 | Structurally usable for review/training |
| Rejected | 1 | 1.005% of samples had a clipped I or Q component; above the severe threshold |
| Exact duplicates | 0 | No byte-identical IQ arrays |
| Statistical outliers | 68 | Preserved for review and excluded from clustering |
| Quality-review flags | 201 | At least one artifact or outlier flag |
| Human labels required | 632 | Every accepted capture is currently unlabeled |

Band backfilling assigned all 632 accepted captures to `2.4 GHz` class 4.
The other six GUI band classes currently contain zero recordings and must be
collected before training or evaluating a seven-band dataset.

The typical, non-outlier data formed two candidate groups:

| Cluster | Captures | Mean RMS | Mean spectral entropy | Interpretation |
|---|---:|---:|---:|---|
| 0 | 64 | -35.02 dB | 0.406 | Lower-power and more spectrally concentrated |
| 1 | 500 | -24.15 dB | 0.819 | Higher-power and more noise-like or wideband |

The silhouette score was 0.701, indicating clear separation in the selected
feature space. Most cluster-0 samples came from session
`20260919T083628Z_c7d46117`, while most cluster-1 samples came from session
`20260919T083643Z_a940d22f`. That session dependence is evidence that the
groups may describe a change in RF conditions rather than two verified device
classes.

## Recommended labeling experiment

Collect separate sessions with a written ground-truth log:

1. Record `background_noise` with the target transmitter powered off.
2. Record each known device alone at several distances, orientations and gains.
3. Record mixed-device scenes separately from single-device classes.
4. Repeat sessions on different days and locations.
5. Keep whole sessions in one split so adjacent windows cannot leak into both
   training and evaluation.
6. Review cluster exemplars and outliers, then fill `human_label` and
   `review_decision` in `review_queue.csv`.

## Commands and outputs

```powershell
python tools/clean_iq_dataset.py --dataset dataset
```

The latest audited output is under
`dataset/cleaned/20260919T102153Z/`. Use `accepted_manifest.jsonl` as the input
index and `engines.iq_preprocessing.preprocess_iq` inside the model data loader.
