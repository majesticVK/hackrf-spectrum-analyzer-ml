# System flowcharts

The PowerPoint contains editable versions of the architecture and control diagrams. System_flowchart.svg is a standalone overview that opens in a browser.

## Data processing

```mermaid
flowchart TD
    A[ReceiverConfig and selected source] --> B{Input source}
    B -->|Simulation| C[Noise + tones + bursts / gain / optional clipping]
    B -->|HackRF RX| D[libhackrf callback / signed IQ / bounded queue]
    C --> E[IQFrame: samples + Fs + center + optional sample index]
    D --> E
    E --> G{Detected capture gap?}
    G -->|Yes| H[Clear averaging / tracks / peak / waterfall]
    H --> F[Remove DC on HackRF / window / FFT / fftshift / normalized power]
    G -->|No| F
    F --> I[Linear averaging then dB]
    I --> J[Measurements and channel power]
    I --> K[Threshold candidates]
    K --> L[RF feature tracking]
    I --> M[Waterfall history]
    J --> N[ProcessingResult with configuration revision]
    L --> N
    M --> N
    N --> O[Latest-result mailbox]
    O --> P[GUI polls every 50 ms / rejects stale revision]
    P --> Q[Spectrum + waterfall + measurement tabs]
```

## Configuration and lifecycle

```mermaid
flowchart TD
    A[User changes controls or preset] --> B[Complete immutable configuration]
    B --> C[Increment revision under lock]
    C --> D{Source or DSP rebuild needed?}
    D -->|Yes| E[Close old source / build new pipeline]
    E --> F[Persist effective hardware settings if revision still current]
    F --> G{Hold enabled?}
    D -->|No| G
    G -->|Yes| H[Wait briefly and check stop or update]
    H --> G
    G -->|No| I[Read and process a frame]
    I --> J[Publish revisioned snapshot]
    J --> K{Stop requested?}
    K -->|No| G
    K -->|Yes| L[Close source / emit stopped / thread finishes]
    M[Window close request] --> N[Request stop and defer closing]
    N --> L
    L --> O[Accept deferred window close]
```

## Candidate detection

```mermaid
flowchart LR
    A[Median bin power] --> B[Add detection threshold above floor]
    B --> C[Mask bins at or above threshold]
    C --> D[Group adjacent bins]
    D --> E[Keep regions at least 2 bins wide]
    E --> F[Report bin edges / center / bandwidth / peak]
    F --> G[Associate nearby candidates over time]
```

The threshold values depend on the active source. The live HackRF desktop path uses a 12 dB candidate threshold (SignalDetectionEngine) and a separate 6 dB peak/floor gate (MeasurementEngine); the simulation path uses 20 dB and 10 dB respectively. Before the FFT, the live HackRF path also subtracts the block mean to remove the zero-IF DC spike, so the peak marker and candidates track real signals rather than the center bin. Flowcharts describe this reviewed source, not a calibrated instrument or a transmitter classifier.
