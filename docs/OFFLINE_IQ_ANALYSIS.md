# Work with recorded IQ without a HackRF

The 7,272 saved IQ captures can be analyzed without a connected receiver.
They represent what was recorded at the time, not the RF environment now. Each
capture stores its tuned `center_frequency_hz` and `sample_rate_hz` alongside
the NumPy IQ file.

To inspect a few existing 2.4 GHz captures from the project root:

```powershell
python tools/analyze_recorded_iq.py --band "2.4 GHz" --limit 5 `
  --output dataset/offline_frequency_preview.csv
```

The script averages FFT power from several locations in each capture, masks a
small DC-spur region and 250 kHz at each sampled edge, and finds energy regions
above the local spectral floor. The console shows up to 20 candidates; the CSV
contains all candidates. Use `--print-limit 0` for a summary-only terminal run.
It reports `peak_frequency_mhz`, the center and width of each candidate region,
and the recorded band. The absolute RF frequency is the saved tuner center plus
the measured baseband frequency offset. `--threshold-db 12` reduces sensitivity;
lower values find weaker candidates but can produce more false positives.
Several nearby candidates can belong to one transmitter. They are not device
identifications, and the relative power is not calibrated dBm. With a 10 MHz
sample rate, one recording covers roughly 5 MHz on either side of its tuned
center; it cannot reveal frequencies outside that saved span.
For a short broadband burst, the strongest FFT bin is not necessarily the
transmitter's channel center. Inspect a spectrogram before interpreting a
recurring peak as a persistent narrowband signal.

The four-band Colab CNN can be trained on existing files without hardware, but
its band labels came from tuner metadata. An IQ-only network cannot reliably
recover the absolute RF band once the receiver has translated the signal to
baseband. Use `config.band_taxonomy.resolve_band` on the known absolute frequency
for a band label instead.

For signal or device classification, the current capture manifest contains
unverified `unlabeled` entries. The cleaning pipeline's clusters and anomaly
scores can prioritize human review, but they do not supply ground truth. Only
sessions whose source is known should receive device/signal labels; keep whole
sessions separate across train, validation, and test. Self-supervised learning
is possible on the unlabeled IQ, but its representations still need verified
labels to support a device-classification accuracy claim.
