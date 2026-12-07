"""Train a compact full-complex spectrogram VGG model from an IQ manifest.

TensorFlow is imported only inside ``main`` so manifest tests and the desktop
application do not require the training dependency. This script is intended
for a CUDA-enabled Google Colab runtime or another training workstation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.manifest import read_jsonl


def _to_complex(stored: np.ndarray) -> np.ndarray:
    """Decode a capture crop to complex64, accepting complex or CS8 (N, 2) int8."""
    stored = np.asarray(stored)
    if np.iscomplexobj(stored):
        return stored.astype(np.complex64, copy=True)
    return ((stored[:, 0].astype(np.float32) + 1j * stored[:, 1].astype(np.float32)) / 128.0).astype(np.complex64)


def load_training_records(manifest: Path) -> tuple[list[dict[str, object]], list[str]]:
    rows = read_jsonl(manifest)
    required = {"class_id", "label", "training_split", "session_id"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError("Training manifest is empty or missing class/split fields.")
    session_splits: dict[str, str] = {}
    for row in rows:
        session = str(row["session_id"])
        split = str(row["training_split"])
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported training split: {split}")
        previous = session_splits.setdefault(session, split)
        if previous != split:
            raise ValueError(f"Session leakage detected for {session}: {previous} and {split}.")
    labels_by_id = {}
    for row in rows:
        labels_by_id[int(row["class_id"])] = str(row["label"])
    if sorted(labels_by_id) != list(range(len(labels_by_id))):
        raise ValueError("class_id values must be contiguous and start at zero.")
    labels = [labels_by_id[index] for index in range(len(labels_by_id))]
    if len(labels) < 2:
        raise ValueError("Training requires at least two classes.")
    for split in ("train", "validation", "test"):
        present = {int(row["class_id"]) for row in rows if row["training_split"] == split}
        if present != set(range(len(labels))):
            raise ValueError(f"Split {split} does not contain every class.")
    return rows, labels


def balanced_limit(
    rows: list[dict[str, object]], maximum_per_class_and_split: int | None, seed: int
) -> list[dict[str, object]]:
    if maximum_per_class_and_split is None or maximum_per_class_and_split <= 0:
        return rows
    grouped: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["training_split"]), int(row["class_id"]))
        grouped.setdefault(key, []).append(row)
    selected = []
    for offset, key in enumerate(sorted(grouped)):
        group = list(grouped[key])
        random.Random(seed + offset).shuffle(group)
        selected.extend(group[:maximum_per_class_and_split])
    return selected


def _build_model(tf, image_size: int, class_count: int):
    inputs = tf.keras.Input((image_size, image_size, 1), name="log_spectrogram")
    x = inputs
    for filters, repetitions in ((32, 2), (64, 2), (128, 2), (256, 2)):
        for _ in range(repetitions):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPool2D(2)(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="class_probability")(x)
    return tf.keras.Model(inputs, outputs, name="rf_complex_spectrogram_vgg")


def _sequence_class(tf):
    class IQSequence(tf.keras.utils.Sequence):
        def __init__(self, records, dataset_root, *, batch_size, window_samples, nfft, hop,
                     image_size, training, seed):
            super().__init__()
            self.records = list(records)
            self.dataset_root = Path(dataset_root)
            self.batch_size = batch_size
            self.window_samples = window_samples
            self.nfft = nfft
            self.hop = hop
            self.image_size = image_size
            self.training = training
            self.seed = seed
            self.epoch = 0
            self.indices = np.arange(len(self.records))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.records) / self.batch_size))

        def on_epoch_end(self):
            if self.training:
                np.random.default_rng(self.seed + self.epoch).shuffle(self.indices)
            self.epoch += 1

        def __getitem__(self, batch_index):
            indices = self.indices[batch_index * self.batch_size : (batch_index + 1) * self.batch_size]
            crops, targets = [], []
            for position in indices:
                row = self.records[int(position)]
                relative = str(row.get("source_iq_path") or row.get("iq_path"))
                stored = np.load(self.dataset_root / relative, mmap_mode="r", allow_pickle=False)
                sample_count = stored.shape[0]
                if sample_count < self.window_samples:
                    raise ValueError(f"{relative} has fewer than {self.window_samples:,} samples.")
                rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + int(position))
                start = int(rng.integers(0, sample_count - self.window_samples + 1)) if self.training else (sample_count - self.window_samples) // 2
                crop = _to_complex(stored[start : start + self.window_samples])
                crop -= np.mean(crop, dtype=np.complex128)
                rms = float(np.sqrt(np.mean(np.abs(crop) ** 2)))
                if rms <= 1e-12:
                    raise ValueError(f"{relative} has zero energy after DC removal.")
                crop /= rms
                if self.training:
                    phase = float(rng.uniform(-np.pi, np.pi))
                    frequency_shift = float(rng.uniform(-0.01, 0.01))
                    n = np.arange(crop.size, dtype=np.float32)
                    crop *= np.exp(1j * (phase + 2 * np.pi * frequency_shift * n)).astype(np.complex64)
                crops.append(crop)
                targets.append(int(row["class_id"]))

            iq = tf.convert_to_tensor(np.stack(crops), dtype=tf.complex64)
            # tf.signal.stft uses a real FFT and rejects complex IQ. Frame the
            # samples explicitly, then retain both FFT halves with a complex FFT.
            frames = tf.signal.frame(iq, frame_length=self.nfft, frame_step=self.hop)
            window = tf.cast(tf.signal.hann_window(self.nfft, dtype=tf.float32), tf.complex64)
            stft = tf.signal.fftshift(tf.signal.fft(frames * window), axes=-1)
            # Log-magnitude spectrogram: phase-invariant and carries the class
            # structure (bandwidth, burst shape). Raw real/imag channels are
            # phase-dominated and do not generalize across independent recordings.
            image = tf.math.log(tf.abs(stft) + 1e-6)[..., tf.newaxis]
            mean = tf.reduce_mean(image, axis=(1, 2, 3), keepdims=True)
            std = tf.math.reduce_std(image, axis=(1, 2, 3), keepdims=True) + 1e-6
            image = (image - mean) / std
            image = tf.image.resize(image, (self.image_size, self.image_size), antialias=True)
            return image.numpy().astype(np.float32), np.asarray(targets, dtype=np.int32)

    return IQSequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a full-complex RF spectrogram classifier.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--window-samples", type=int, default=131_072)
    parser.add_argument("--nfft", type=int, default=256)
    parser.add_argument("--hop", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-per-class-split", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import tensorflow as tf
    except ImportError:
        print("[ERROR] TensorFlow is required. Run this trainer in the supplied Google Colab notebook.", file=sys.stderr)
        return 1

    tf.keras.utils.set_random_seed(args.seed)
    rows, labels = load_training_records(args.manifest)
    rows = balanced_limit(rows, args.max_per_class_split, args.seed)
    split_rows = {
        split: [row for row in rows if row["training_split"] == split]
        for split in ("train", "validation", "test")
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    IQSequence = _sequence_class(tf)
    common = dict(
        dataset_root=args.dataset_root.resolve(), batch_size=args.batch_size,
        window_samples=args.window_samples, nfft=args.nfft, hop=args.hop,
        image_size=args.image_size, seed=args.seed,
    )
    train_data = IQSequence(split_rows["train"], training=True, **common)
    validation_data = IQSequence(split_rows["validation"], training=False, **common)
    test_data = IQSequence(split_rows["test"], training=False, **common)

    model = _build_model(tf, args.image_size, len(labels))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    train_counts = Counter(int(row["class_id"]) for row in split_rows["train"])
    total = sum(train_counts.values())
    class_weight = {class_id: total / (len(labels) * count) for class_id, count in train_counts.items()}

    class EpochTextLogger(tf.keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            line = (
                f"Training: epochs={args.epochs} | batch_size={args.batch_size} | "
                f"train={len(split_rows['train'])} | validation={len(split_rows['validation'])} | "
                f"test={len(split_rows['test'])}"
            )
            (output / "epoch_metrics.txt").write_text(line + "\n", encoding="utf-8")
            print(line, flush=True)

        def on_epoch_begin(self, epoch, logs=None):
            self.current_epoch = epoch

        def on_train_batch_end(self, batch, logs=None):
            logs = logs or {}
            line = (
                f"Epoch {self.current_epoch + 1:02d}/{args.epochs:02d} | "
                f"step {batch + 1:03d}/{len(train_data):03d} | batch_size={args.batch_size} | "
                f"running_loss={float(logs.get('loss', float('nan'))):.4f} | "
                f"running_accuracy={float(logs.get('accuracy', float('nan'))):.2%}"
            )
            with (output / "epoch_metrics.txt").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print(line, flush=True)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            line = (
                f"Epoch {epoch + 1:02d}/{args.epochs:02d} | batch_size={args.batch_size} | "
                f"train_accuracy={float(logs.get('accuracy', float('nan'))):.2%} | "
                f"val_accuracy={float(logs.get('val_accuracy', float('nan'))):.2%} | "
                f"train_loss={float(logs.get('loss', float('nan'))):.4f} | "
                f"val_loss={float(logs.get('val_loss', float('nan'))):.4f}"
            )
            with (output / "epoch_metrics.txt").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print(line, flush=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(output / "best.keras", monitor="val_accuracy", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6),
        tf.keras.callbacks.CSVLogger(output / "history.csv"),
        EpochTextLogger(),
    ]
    history = model.fit(train_data, validation_data=validation_data, epochs=args.epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=0)
    model.save(output / "final.keras")
    evaluation = model.evaluate(test_data, return_dict=True, verbose=0)
    probability = model.predict(test_data, verbose=0)
    predicted = np.argmax(probability, axis=1)
    expected = np.concatenate([test_data[index][1] for index in range(len(test_data))])
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    for truth, guess in zip(expected, predicted):
        confusion[int(truth), int(guess)] += 1
    report = {
        "labels": labels,
        "test_metrics": {name: float(value) for name, value in evaluation.items()},
        "confusion_matrix": confusion.tolist(),
        "records": {split: len(values) for split, values in split_rows.items()},
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "batch_size": args.batch_size,
        "model_parameters": int(model.count_params()),
        "input": {"window_samples": args.window_samples, "nfft": args.nfft,
                  "hop": args.hop, "image_size": args.image_size, "channels": ["log_magnitude"]},
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    test_accuracy = float(evaluation.get("accuracy", float("nan")))
    final_line = f"Held-out test accuracy={test_accuracy:.2%} | batch_size={args.batch_size} | epochs_completed={report['epochs_completed']}"
    with (output / "epoch_metrics.txt").open("a", encoding="utf-8") as stream:
        stream.write(final_line + "\n")
    print(final_line, flush=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
