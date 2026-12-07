# Transfer the four-band pilot dataset to Google Colab

The current raw IQ collection occupies 56.82 GiB. The `cleaned` directory is
only 286 MiB because it stores quality decisions, statistical features and
manifests; it does **not** contain transformed copies of IQ samples. Training
loads the selected original `.npy` files from `captures` and applies DC
removal, RMS scaling and spectrogram conversion in memory.

The tested upload package is `colab_upload/colab_band4_100_seed2026.zip`
(9.378 GiB). It contains 1,200 accepted IQ captures: 100 per class in each of
the train, validation and test splits. The 12 original session boundaries and
the four classes 1.2, 2.4, 5.2 and 5.8 GHz are preserved. 915 MHz is excluded.

1. In Google Drive, open **My Drive/RF** and upload the single ZIP file above.
   Wait until the upload completes; do not extract it in Drive. The notebook
   also accepts the ZIP if it was renamed, or an already-extracted package.
2. Open [Google Colab](https://colab.research.google.com/). Choose **File →
   Upload notebook** and select `notebooks/RF_IQ_Training_Colab.ipynb` from this
   project. Google documents this import path in its Colab FAQ.
3. Choose **Runtime → Change runtime type → GPU**, connect, and run the notebook
   cells in order. The first cell mounts Drive; approve that access for your own
   notebook. The notebook searches the `RF` folder for the package.
4. The notebook checks free Colab disk space, copies and extracts the ZIP to
   `/content`, confirms all 1,200 IQ paths and all 12 class/split groups,
   patches the complex-IQ FFT in the already-uploaded trainer, trains the
   four-class model, evaluates held-out sessions, and saves checkpoints and
   evaluation under `My Drive/RF/training_runs/<run-id>`.

The notebook defaults to `EPOCHS = 40` for the pilot run. The trainer may finish
earlier if validation accuracy stops improving for eight epochs. Colab GPU
availability, disk capacity and runtime duration can change, so the notebook
checks the first two at runtime.
Model checkpoints are written directly to the `RF` folder as training runs.
Each run also writes `epoch_metrics.txt` and `history.csv` there. The notebook
prints running training loss and accuracy after every batch, along with the
epoch number, step number and batch size. After each epoch, it prints the full
training and validation loss and accuracy; validation metrics are not available
at every training step. It prints held-out test accuracy after training.
`epoch_metrics.txt` contains these live text lines, while `history.csv` has one
row per completed epoch. Actual accuracy values are measured in Colab and
cannot be predicted beforehand.

This is **training from initialization**, not fine-tuning the public
`rf-signal-intelligence` checkpoint: its public repository does not distribute
model weights. Its canonical loader also expects differently named `.pt` files
and its published targets are seven drone/device classes, not these four
frequency bands.

## Rebuild the package with a different size

After regenerating the four-band training manifest, run:

```powershell
python tools/package_colab_dataset.py `
  --project-root . `
  --manifest dataset/training/band_no_915_20260919T131151Z/manifest.jsonl `
  --output colab_upload/colab_band4_100_seed2026.zip `
  --per-class-split 100
```

Choose a new output name if the old package already exists; the tool does not
overwrite it. Increasing `--per-class-split` increases the upload size. The
trainer uses the selected full manifest inside the ZIP, so no separate upload
of the 286 MiB cleaning reports or the 56.82 GiB raw tree is needed for this
pilot.
