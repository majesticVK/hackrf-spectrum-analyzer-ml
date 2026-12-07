# HackRF live RF input

The SA application supports two IQ sources:

- **Simulation**: deterministic synthetic RF used for development and validation.
- **HackRF (RX)**: real receive-only IQ samples from a connected HackRF.

The live backend uses the native `libhackrf` API directly. It does **not** use the
SoapySDR Python binding, because the Windows RadioConda environment used for this
project can enumerate HackRF through `SoapySDRUtil` while the Python binding
cannot open the native module reliably.

## Windows setup used for this project

The previous project documentation describes this host stack (not revalidated during the September 2026 review):

- HackRF Pro connected directly by USB
- RadioConda installed at `C:\RadioConda`
- native library: `C:\RadioConda\Library\bin\hackrf-0.dll`
- HackRF tools such as `hackrf_info.exe` and `hackrf_transfer.exe`

The native diagnostic can be run from the project root:

```powershell
C:\RadioConda\python.exe tools\hackrf_diagnostic.py
```

Optional parameters:

```powershell
C:\RadioConda\python.exe tools\hackrf_diagnostic.py `
  --frequency 100000000 `
  --sample-rate 2000000 `
  --samples 100000 `
  --gain 0
```

The backend clamps the requested sample rate to the HackRF RX hardware range
used here, **2 to 20 MS/s**. The actual rate is returned in the `IQFrame` and
propagated into the FFT axis, so the GUI does not pretend a 1 MS/s request is
actually 1 MS/s on the HackRF.

## GUI workflow

1. Start the application.
2. In **IQ SOURCE**, select **HackRF (RX)**.
3. Set the center frequency.
4. Set a span of **8 MHz** for the initial test. The backend also accepts 2–20 MS/s.
5. Set gain conservatively, for example **0 to 20 dB**.
6. Press **Start**.
7. The spectrum and waterfall should now be driven by real IQ samples.
8. Switch back to **Simulation** at any time. The same FFT, measurement,
   detection, RF-analysis, and waterfall pipeline is reused.

Changing the source or receiver configuration closes the old source and rebuilds
the dependent pipeline. Previous detections and waterfall rows are cleared so
old simulated data cannot remain on the live RF display.

## RF model

For a complex IQ stream:

- center frequency = tuned RF frequency
- observable complex bandwidth = sample rate
- FFT resolution = `sample_rate / fft_size`
- FFT frequency offsets are centered around 0 Hz
- displayed absolute frequency = center frequency + FFT offset

The HackRF CS8 RX stream is converted to normalized `complex64` I/Q samples
before entering the existing `IQFrame` interface.

## Receive-only constraint

`HackRFSource` only calls the native RX setup/stream/stop/close functions.
It does not expose or invoke HackRF TX operations. The project is therefore a
passive RF monitoring/spectrum-analysis application.

## Troubleshooting

### HackRF is detected but no IQ arrives

First verify the native tool path independently:

```powershell
C:\RadioConda\Library\bin\hackrf_info.exe
```

Then verify a short RX capture:

```powershell
C:\RadioConda\Library\bin\hackrf_transfer.exe `
  -r test.iq `
  -f 100000000 `
  -s 2000000 `
  -n 100000
```

A successful capture confirms that the USB/control and sustained RX data paths
are working before debugging the GUI.

### Sample-rate error

This HackRF host build requires at least **2 MS/s**. The live source automatically
clamps lower GUI requests to 2 MS/s and reports the effective rate to the GUI.

### No signal on the spectrum

Check the antenna, tuned center frequency, gain, and whether the signal is
inside the current `sample_rate / 2` offset from the center. Start with an
8 MHz span and a known local RF source rather than expecting every frequency
band to contain a visible signal.

### Native library not found

Set:

```powershell
$env:HACKRF_LIBHACKRF="C:\RadioConda\Library\bin\hackrf-0.dll"
```

before launching the application.

## Review clarifications

The effective sample rate and quantized gain now persist across worker iterations.
The worker chooses FFT length again after rate normalization. It uses the default
baseband filter selection rather than passing an outdated requested sample rate as filter bandwidth.

The supported range of 2–20 MS/s does not imply equally good analog filtering at every rate.
Great Scott Gadgets advises against rates below 8 MS/s because adjacent energy can alias.
For narrow observation, proper digital filtering and decimation would be a future addition.
See [official sampling guidance](https://hackrf.readthedocs.io/en/stable/sampling_rate.html).

The callback records sample positions and discarded queue blocks. A frame crossing a detected
queue gap restarts at the next contiguous block. DSP averaging, tracking and waterfall history
reset on a detected gap. This cannot detect USB samples lost before the application callback.
The display is a spectrum monitor, not a lossless recorder. Processing time excludes time spent
waiting in the RX queue and is not end-to-end latency.

Device probing opens only the first available device. Serial-based selection and full device
inventory are not implemented. Live RF behavior and power calibration require physical validation.
