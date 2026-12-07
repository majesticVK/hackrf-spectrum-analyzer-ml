# Offline 2.4 GHz candidate review

Three existing recording sessions were inspected without a connected HackRF.
For each session, the scanner analyzed 100 saved IQ captures at a 12 dB
noise-relative threshold, excluding 50 kHz around DC and 250 kHz at each
sampling-span edge. It found:

| Session | AMP | Captures with candidates | Candidate regions |
|---|---|---:|---:|
| A, `20260919T105058Z_5e8a5367` | on | 77 | 318 |
| B, `20260919T112437Z_57d48376` | off | 44 | 193 |
| C, `20260919T113042Z_0ec97708` | off | 32 | 146 |

The region counts are not counts of transmitters. The sessions also differ in
receiver AMP setting, so the counts cannot be read as a direct change in RF
activity. One session contains many adjacent captures, not many independent
experiments.

The accompanying [spectrogram comparison](Offline_2p4_candidate_spectrograms.png)
shows representative captures near 2446 and 2453 MHz. In these examples,
strong features appear mainly as short, relatively broadband time-localized
bursts rather than stable horizontal narrowband carriers at the dashed review
frequencies. That is a visual observation about these six captures, not an
identification of the source. A burst can create several candidate regions and
its strongest FFT bin need not be the transmitter's center frequency.

For the user's current goal, the next defensible output is an offline record of
candidate RF activity with capture time, tuned center, candidate region, and
review status. Absolute frequency comes from the recorded tuner center plus
the FFT offset. Device/signal labels still require known ground truth; the
existing capture labels are `unlabeled`. A classifier trained on those labels
cannot honestly identify a transmitter.
