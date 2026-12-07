# DGX Spark transfer and training

## Audited dataset selection

The prepared run `band_no_915_20260919T131151Z` deliberately excludes 915 MHz
and every session with fewer than 100 accepted captures. It contains:

| Class | Useful sessions | Captures |
|---|---:|---:|
| 1.2 GHz | 3 | 1,523 |
| 2.4 GHz | 3 | 1,771 |
| 5.2 GHz | 3 | 1,941 |
| 5.8 GHz | 3 | 1,517 |
| **Total** | **12** | **6,752** |

The exact transfer inventory is
`dataset/training/band_no_915_20260919T131151Z/transfer_files.txt`. It contains
13,523 files totaling 52.771 GiB: the selected IQ files, their JSON sidecars,
the 12 session records, the prepared manifests and the native trainer.

Do not transfer `dataset/cleaned`, manifest backups, `.build`, `tmp`, GUI code,
PDF/PPT deliverables, tests, or the 915 MHz capture folder for this run.

## Transfer the prepared archive with SCP

The single-file archive is `dgx_upload/rf_band4_no915_full.tar` (52.781 GiB).
Its 13,523 members were compared with the transfer inventory; no file is
missing or extra, and it contains no 915 MHz capture. The accompanying
`dgx_upload/rf_band4_no915_full.tar.sha256` is for transfer verification.

On the DGX Spark, first check that its home filesystem has roughly 110 GiB
available for the archive plus extracted data:

```bash
df -h ~
mkdir -p ~/SA_RF_HackRF
```

In Windows PowerShell, from this project root, replace `USER` and `SPARK_IP`
with the Linux username and the DGX Spark's LAN IP address:

```powershell
scp.exe .\dgx_upload\rf_band4_no915_full.tar USER@SPARK_IP:/home/USER/SA_RF_HackRF/
scp.exe .\dgx_upload\rf_band4_no915_full.tar.sha256 USER@SPARK_IP:/home/USER/SA_RF_HackRF/
```

Then on the DGX Spark:

```bash
cd ~/SA_RF_HackRF
sha256sum -c rf_band4_no915_full.tar.sha256
tar -xf rf_band4_no915_full.tar
wc -l dataset/training/band_no_915_20260919T131151Z/manifest.jsonl
```

The checksum must print `OK`; the manifest must contain 6,752 lines.

## Alternative: stream without storing the archive on DGX

From PowerShell in the project root, replace `USER` and `SPARK_HOST`:

```powershell
tar.exe -cf - -T dataset\training\band_no_915_20260919T131151Z\transfer_files.txt |
  ssh.exe USER@SPARK_HOST "mkdir -p ~/SA_RF_HackRF && tar -xf - -C ~/SA_RF_HackRF"
```

Verify the destination before training:

```bash
cd ~/SA_RF_HackRF
wc -l dataset/training/band_no_915_20260919T131151Z/manifest.jsonl
du -sh dataset
```

The manifest should contain 6,752 lines.

## Train the native four-class model

DGX Spark is ARM64. Use an NVIDIA TensorFlow container whose Frameworks Support
Matrix explicitly lists Arm SBSA support instead of replacing its optimized
TensorFlow build with a generic pip wheel. Mount `~/SA_RF_HackRF` at the same
project root inside the container, then run:

```bash
python training/train_spectrogram_vgg.py \
  --manifest dataset/training/band_no_915_20260919T131151Z/manifest.jsonl \
  --dataset-root dataset \
  --output models/band_no_915 \
  --epochs 40 \
  --batch-size 8
```

Start with `--epochs 2 --max-per-class-split 40` as a smoke test. A successful
full run writes `best.keras`, `final.keras`, `labels.json`, `history.csv`, and
`evaluation.json` (including the confusion matrix) under `models/band_no_915`.

## Relationship to `rf-signal-intelligence`

The public repository cannot fine-tune its advertised NoisyDroneRFv2 model by
itself because it intentionally excludes the trained `.keras` checkpoint. Its
canonical loader also only discovers files named
`IQdata_sample*_target*_snr*.pt`; these captures are complex64 `.npy` files with
session metadata. Its seven targets are device classes (DJI, FutabaT14,
FutabaT7, Graupner, Noise, Taranis and Turnigy), while this dataset's four
targets are frequency-band labels.

Without a compatible pretrained checkpoint, use the repository as an
architecture reference and train the supplied four-class model from
initialization. If a compatible checkpoint is obtained later, transfer that
`.keras` file separately and adapt the final classification head and loader;
preserve the session-level split in this manifest.
