# Band-aware dataset and classification framework

## Stable GUI band targets

Every new recording stores the selected GUI band independently from its signal
label. Existing recordings are backfilled from center frequency when the
cleaner runs.

| Class ID | Band | Dataset range | GUI center |
|---:|---|---|---:|
| 0 | 433 MHz | 433.05–434.79 MHz | 433.920 MHz |
| 1 | 868 MHz | 863–870 MHz | 868.300 MHz |
| 2 | 915 MHz | 902–928 MHz | 915 MHz |
| 3 | 1.2 GHz | 1.2–1.3 GHz | 1.240 GHz |
| 4 | 2.4 GHz | 2.4–2.5 GHz | 2.450 GHz |
| 5 | 5.2 GHz | 5.15–5.35 GHz | 5.200 GHz |
| 6 | 5.8 GHz | 5.725–5.875 GHz | 5.800 GHz |

These are application dataset ranges around the seven GUI presets. They are
not regulatory-allocation claims.

## Two independent labels

```text
label = "drone_remote"        # What emitted the signal
band_name = "2.4 GHz"         # Where the receiver was tuned
band_class_id = 4              # Stable numerical training target
center_frequency_hz = 2.45e9  # Exact capture configuration
```

Keeping both prevents a common mistake: using `2.4 GHz` as though it meant
`Wi-Fi` or `drone`. Many signal families share the same band.

## Signal-processing limitation

HackRF mixes the selected RF center to complex baseband. After that operation,
an identical waveform captured at 2.4 GHz and 5.2 GHz can produce identical IQ.
A model receiving only normalized baseband IQ may therefore have no physical
information from which to recover the original RF band.

The tuner already knows the exact center frequency, so band identification is
normally deterministic metadata rather than an ML problem. The band target is
still valuable for selecting a per-band classifier, reporting metrics by band,
training a multi-task model with suitable RF context, and checking dataset
coverage.

Do not feed `center_frequency_hz`, `band_name` or a band one-hot vector into a
model whose prediction target is `band_class_id`; that directly gives the
answer to the model and creates label leakage.

## Dataset flow

```mermaid
flowchart LR
    A[GUI band button] --> B[HackRF tuning]
    A --> C[band name + class ID]
    B --> D[Raw baseband IQ]
    C --> E[Capture JSON]
    D --> F[Cleaning pipeline]
    E --> F
    F --> G[Accepted manifest]
    F --> H[Per-band manifests]
    H --> I[Per-band or multi-task training]
```

Each cleaning run writes `band_classes.json`, `band_summary.csv`, and one
manifest per populated band under `bands/`. `preprocess_band_example` loads IQ
as two float32 channels and returns the stable class ID target.

