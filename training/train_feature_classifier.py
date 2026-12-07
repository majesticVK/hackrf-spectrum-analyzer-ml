"""Train a random-forest signal classifier on the manifest's spectral features.

For a dataset of ~1500 short captures, a from-scratch spectrogram CNN has far too
many parameters and collapses to a majority class. The cleaning pipeline already
computes compact, physically meaningful descriptors per capture (occupied
bandwidth, spectral flatness/entropy, crest factor, envelope variation, ...).
A small random forest on those features separates the classes robustly, trains in
seconds on a CPU (no GPU/Colab), and never collapses.

The model is a plain-Python/JSON random forest so live inference in the desktop
app needs only numpy (see ``engines/feature_classifier.py``).

Usage:
    python training/train_feature_classifier.py \
        --manifest dataset/training/<stamp>/manifest.jsonl \
        --output models/feature_rf
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.manifest import read_jsonl

# Power-INVARIANT shape descriptors: independent of distance/gain, so a model
# built on them generalizes to captures recorded at other signal strengths.
# Absolute-power features (rms_db, peak) are deliberately excluded -- including
# them lowered held-out accuracy by letting the model key on session loudness.
DEFAULT_FEATURES = [
    "occupied_bandwidth_99",
    "spectral_flatness",
    "spectral_entropy",
    "spectral_centroid",
    "peak_to_rms_db",
    "envelope_variation",
    "iq_correlation",
    "zero_fraction",
    "dc_ratio_db",
    "iq_imbalance_db",
]


def load_records(manifest: Path) -> tuple[list[dict], list[str]]:
    rows = read_jsonl(manifest)
    required = {"class_id", "label", "training_split", "session_id"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError("Training manifest is empty or missing class/split fields.")
    labels_by_id: dict[int, str] = {}
    for row in rows:
        labels_by_id[int(row["class_id"])] = str(row["label"])
    if sorted(labels_by_id) != list(range(len(labels_by_id))):
        raise ValueError("class_id values must be contiguous and start at zero.")
    return rows, [labels_by_id[i] for i in range(len(labels_by_id))]


def build_matrix(rows, split, features):
    selected = [row for row in rows if row["training_split"] == split]
    matrix = np.asarray(
        [[float(row.get(name, 0.0) or 0.0) for name in features] for row in selected],
        dtype=np.float64,
    )
    targets = np.asarray([int(row["class_id"]) for row in selected], dtype=np.int64)
    return matrix, targets


# --------------------------------------------------------------------------- #
# Random forest (pure numpy). Each tree is serialized to a flat node list:
#   internal node -> [feature_index, threshold, left_index, right_index]
#   leaf node     -> [-1, [class probabilities...], -1, -1]
# --------------------------------------------------------------------------- #
def _best_split(x_column, weighted_onehot, min_leaf):
    """Return (threshold, gini) minimizing child impurity for one sorted feature."""
    order = np.argsort(x_column, kind="stable")
    values = x_column[order]
    onehot = weighted_onehot[order]
    cumulative = np.cumsum(onehot, axis=0)
    total = cumulative[-1]
    left = cumulative[:-1]
    right = total - left
    left_weight = left.sum(axis=1)
    right_weight = right.sum(axis=1)
    changes = values[1:] != values[:-1]
    counts_left = np.arange(1, values.size)
    valid = changes & (counts_left >= min_leaf) & ((values.size - counts_left) >= min_leaf)
    if not np.any(valid):
        return None
    safe_left = np.maximum(left_weight, 1e-12)
    safe_right = np.maximum(right_weight, 1e-12)
    gini_left = 1.0 - np.sum(left**2, axis=1) / safe_left**2
    gini_right = 1.0 - np.sum(right**2, axis=1) / safe_right**2
    weighted = (left_weight * gini_left + right_weight * gini_right) / (left_weight + right_weight)
    weighted = np.where(valid, weighted, np.inf)
    best = int(np.argmin(weighted))
    if not np.isfinite(weighted[best]):
        return None
    threshold = 0.5 * (values[best] + values[best + 1])
    return threshold, float(weighted[best])


def _grow_tree(features, targets, weights, class_count, max_depth, min_leaf, max_features, rng):
    nodes: list[list] = []
    importance = np.zeros(features.shape[1], dtype=np.float64)

    def node_probabilities(indices):
        counts = np.bincount(targets[indices], weights=weights[indices], minlength=class_count)
        total = counts.sum()
        return counts / total if total > 0 else np.full(class_count, 1.0 / class_count)

    def recurse(indices, depth):
        node_id = len(nodes)
        nodes.append(None)
        probabilities = node_probabilities(indices)
        pure = np.count_nonzero(probabilities > 0) <= 1
        if pure or depth >= max_depth or indices.size < 2 * min_leaf:
            nodes[node_id] = [-1, probabilities.tolist(), -1, -1]
            return node_id
        candidates = rng.choice(features.shape[1], size=max_features, replace=False)
        onehot = np.zeros((indices.size, class_count), dtype=np.float64)
        onehot[np.arange(indices.size), targets[indices]] = weights[indices]
        parent_counts = onehot.sum(axis=0)
        parent_weight = parent_counts.sum()
        parent_gini = 1.0 - np.sum(parent_counts**2) / max(parent_weight, 1e-12) ** 2
        best = None
        for feature_index in candidates:
            found = _best_split(features[indices, feature_index], onehot, min_leaf)
            if found is None:
                continue
            threshold, child_gini = found
            if best is None or child_gini < best[2]:
                best = (int(feature_index), threshold, child_gini)
        if best is None:
            nodes[node_id] = [-1, probabilities.tolist(), -1, -1]
            return node_id
        feature_index, threshold, child_gini = best
        mask = features[indices, feature_index] <= threshold
        left_indices, right_indices = indices[mask], indices[~mask]
        if left_indices.size < min_leaf or right_indices.size < min_leaf:
            nodes[node_id] = [-1, probabilities.tolist(), -1, -1]
            return node_id
        importance[feature_index] += parent_weight * (parent_gini - child_gini)
        left_id = recurse(left_indices, depth + 1)
        right_id = recurse(right_indices, depth + 1)
        nodes[node_id] = [feature_index, float(threshold), left_id, right_id]
        return node_id

    recurse(np.arange(features.shape[0]), 0)
    return nodes, importance


def train_forest(features, targets, class_count, *, trees, max_depth, min_leaf, seed):
    rng = np.random.default_rng(seed)
    max_features = max(1, int(round(np.sqrt(features.shape[1]))))
    class_indices = [np.where(targets == c)[0] for c in range(class_count)]
    per_class = max(len(idx) for idx in class_indices)  # balanced bootstrap
    forest: list[list] = []
    importance_total = np.zeros(features.shape[1], dtype=np.float64)
    for tree_index in range(trees):
        tree_rng = np.random.default_rng(seed + 1 + tree_index)
        drawn = np.concatenate([
            tree_rng.choice(idx, size=per_class, replace=True)
            for idx in class_indices if idx.size > 0
        ])
        tree_rng.shuffle(drawn)
        weights = np.ones(drawn.size, dtype=np.float64)
        nodes, importance = _grow_tree(
            features[drawn], targets[drawn], weights, class_count,
            max_depth, min_leaf, max_features, tree_rng,
        )
        forest.append(nodes)
        importance_total += importance
    if importance_total.sum() > 0:
        importance_total /= importance_total.sum()
    return forest, importance_total


def predict_proba(forest, features):
    features = np.atleast_2d(np.asarray(features, dtype=np.float64))
    class_count = len(forest[0][0][1]) if forest and forest[0][0][0] < 0 else None
    if class_count is None:
        for tree in forest:
            for node in tree:
                if node[0] < 0:
                    class_count = len(node[1])
                    break
            if class_count is not None:
                break
    totals = np.zeros((features.shape[0], class_count), dtype=np.float64)
    for tree in forest:
        for row in range(features.shape[0]):
            node = 0
            while True:
                feature_index, payload, left, right = tree[node]
                if feature_index < 0:
                    totals[row] += np.asarray(payload, dtype=np.float64)
                    break
                node = left if features[row, feature_index] <= payload else right
    return totals / max(1, len(forest))


def confusion(expected, predicted, class_count):
    matrix = np.zeros((class_count, class_count), dtype=int)
    for truth, guess in zip(expected, predicted):
        matrix[int(truth), int(guess)] += 1
    return matrix


def resolve_groups(specs, labels):
    """Parse ``--group "Name=a,b"`` specs, or default to merging BT + RC drone.

    A reporting group collapses physically similar classes so the model can be
    scored (and can alert) on a category it separates reliably, instead of on a
    within-category split it does not (e.g. Bluetooth vs the RC drone).
    """
    groups: dict[str, list[str]] = {}
    if specs:
        for spec in specs:
            name, _, members = str(spec).partition("=")
            valid = [m.strip() for m in members.split(",") if m.strip() in labels]
            if len(valid) >= 2:
                groups[name.strip() or "group"] = valid
        return groups
    if "bluetooth" in labels and "rc_drone" in labels:
        return {"2.4 GHz hopper": ["bluetooth", "rc_drone"]}
    return {}


def grouped_report(labels, groups, expected, probabilities):
    """Return (group_names, confusion, accuracy) using summed group probabilities.

    This matches ``engines.feature_classifier`` exactly: the grouped prediction is
    the argmax over probabilities summed within each group, not the group of the
    fine-grained argmax -- so the reported number is what the live app will do.
    """
    label_group = {member: name for name, members in groups.items() for member in members}
    keys: list[str] = []
    for label in labels:
        key = label_group.get(label, label)
        if key not in keys:
            keys.append(key)
    index_of = {key: i for i, key in enumerate(keys)}

    def key_index(class_id):
        return index_of[label_group.get(labels[int(class_id)], labels[int(class_id)])]

    grouped_prob = np.zeros((probabilities.shape[0], len(keys)), dtype=np.float64)
    for column, label in enumerate(labels):
        grouped_prob[:, index_of[label_group.get(label, label)]] += probabilities[:, column]
    predicted = grouped_prob.argmax(axis=1)
    truth = np.asarray([key_index(t) for t in expected], dtype=int)
    matrix = np.zeros((len(keys), len(keys)), dtype=int)
    for t, g in zip(truth, predicted):
        matrix[t, g] += 1
    accuracy = float(np.mean(predicted == truth)) if truth.size else float("nan")
    return keys, matrix, accuracy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a random-forest RF signal classifier.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=14)
    parser.add_argument("--min-leaf", type=int, default=2)
    parser.add_argument("--fft-size", type=int, default=4096)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--window-samples", type=int, default=131_072)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--group", action="append", default=None,
        help='Reporting group as "Name=label1,label2" (repeatable). Defaults to '
             'merging bluetooth+rc_drone (both 2.4 GHz hoppers) when both exist.',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows, labels = load_records(args.manifest)
    class_count = len(labels)
    features = list(DEFAULT_FEATURES)
    groups = resolve_groups(args.group, labels)

    train_x, train_y = build_matrix(rows, "train", features)
    val_x, val_y = build_matrix(rows, "validation", features)
    test_x, test_y = build_matrix(rows, "test", features)
    if train_x.size == 0 or test_x.size == 0:
        raise SystemExit("Manifest has no train/test rows.")

    forest, importance = train_forest(
        train_x, train_y, class_count,
        trees=args.trees, max_depth=args.max_depth, min_leaf=args.min_leaf, seed=args.seed,
    )

    def accuracy(matrix, targets):
        if matrix.size == 0:
            return float("nan"), None
        predicted = predict_proba(forest, matrix).argmax(axis=1)
        return float(np.mean(predicted == targets)), predicted

    train_acc, _ = accuracy(train_x, train_y)
    val_acc, _ = accuracy(val_x, val_y) if val_x.size else (float("nan"), None)
    test_proba = predict_proba(forest, test_x)
    test_pred = test_proba.argmax(axis=1)
    test_acc = float(np.mean(test_pred == test_y))
    matrix = confusion(test_y, test_pred, class_count)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = {
        "model_type": "random_forest",
        "labels": labels,
        "features": features,
        "trees": forest,
        "fft_size": args.fft_size,
        "segments": args.segments,
        "window_samples": args.window_samples,
        "groups": groups,
    }
    (output / "feature_model.json").write_text(json.dumps(model), encoding="utf-8")
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")

    per_class_recall = {
        labels[i]: (float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None)
        for i in range(class_count)
    }
    group_keys, group_matrix, group_acc = grouped_report(labels, groups, test_y, test_proba)
    report = {
        "model_type": "random_forest",
        "labels": labels,
        "features": features,
        "groups": groups,
        "feature_importance": {features[i]: float(importance[i]) for i in range(len(features))},
        "test_metrics": {"accuracy": test_acc},
        "grouped_test_accuracy": group_acc,
        "grouped_labels": group_keys,
        "grouped_confusion_matrix": group_matrix.tolist(),
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "confusion_matrix": matrix.tolist(),
        "per_class_recall": per_class_recall,
        "records": {
            "train": int(train_x.shape[0]),
            "validation": int(val_x.shape[0]),
            "test": int(test_x.shape[0]),
        },
        "trees": args.trees,
        "max_depth": args.max_depth,
        "min_leaf": args.min_leaf,
        "input": {"fft_size": args.fft_size, "segments": args.segments,
                  "window_samples": args.window_samples},
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"train_accuracy      = {train_acc*100:.1f}%")
    print(f"validation_accuracy = {val_acc*100:.1f}%")
    print(f"TEST ACCURACY       = {test_acc*100:.1f}%   ({args.trees} trees)")
    print("\nConfusion matrix (rows = truth, cols = predicted):")
    print("truth\\pred".ljust(16), "  ".join(l[:7].rjust(7) for l in labels))
    for i, matrix_row in enumerate(matrix):
        print(labels[i].ljust(16), "  ".join(f"{v:7d}" for v in matrix_row))
    if groups:
        print(f"\nReporting groups: {groups}")
        print(f"GROUPED TEST ACCURACY = {group_acc*100:.1f}%   (collapsing grouped classes)")
        print("truth\\pred".ljust(16), "  ".join(k[:7].rjust(7) for k in group_keys))
        for i, matrix_row in enumerate(group_matrix):
            print(group_keys[i][:16].ljust(16), "  ".join(f"{v:7d}" for v in matrix_row))
    print("\nPer-class recall:")
    for name, value in per_class_recall.items():
        print(f"  {name.ljust(16)} {'n/a' if value is None else f'{value*100:5.1f}%'}")
    print("\nFeature importance (Gini):")
    for name, value in sorted(report["feature_importance"].items(), key=lambda kv: -kv[1]):
        print(f"  {name.ljust(22)} {value*100:5.1f}%")
    print(f"\nSaved model -> {output / 'feature_model.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
