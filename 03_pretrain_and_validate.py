"""MLM continued pre-training of distilroberta-base on filesystem metadata,
with before/after clustering evaluation against a labeled golden dataset.

Usage:
    python 03_pretrain_and_validate.py \\
        --corpus corpus.txt \\
        --golden golden_dataset.csv \\
        --epochs 3 \\
        --batch-size 16 \\
        --output-dir ./out

Outputs (in --output-dir):
    embeddings_before.npy, embeddings_after.npy
    scatter_before.png, scatter_after.png
    results.json
    mlm_finetuned/  (final model + tokenizer)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ----- Pure helpers (covered by tests/test_validate_helpers.py) ----------------


def format_metadata_line(row: dict) -> str:
    """Render a golden-dataset row in the SAME format the crawler writes.

    The CSV column is `Permissions` but the rendered string uses `Perms:` so it
    matches the corpus the model was pre-trained on.
    """
    return (
        f"Path: {row['Path']} | "
        f"Size: {row['Size']} | "
        f"Owner: {row['Owner']} | "
        f"Perms: {row['Permissions']}"
    )


def mean_pool(hidden_states: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Mean-pool token embeddings, ignoring padding tokens.

    hidden_states: (B, T, D) float
    attention_mask: (B, T) int (1 for real tokens, 0 for padding)
    returns: (B, D) float
    """
    mask = attention_mask.astype(np.float32)[:, :, None]  # (B, T, 1)
    summed = (hidden_states * mask).sum(axis=1)           # (B, D)
    counts = mask.sum(axis=1).clip(min=1.0)               # (B, 1)
    return summed / counts


def hungarian_remap(cluster_ids: list[int], true_labels: list[str]) -> list[str]:
    """Assign each cluster id to the true label that maximizes overlap, via
    the Hungarian algorithm on the negative confusion matrix."""
    from scipy.optimize import linear_sum_assignment

    labels_unique = sorted(set(true_labels))
    n_labels = len(labels_unique)
    n_clusters = max(cluster_ids) + 1
    label_to_idx = {l: i for i, l in enumerate(labels_unique)}

    # Confusion: rows = clusters, cols = true labels.
    size = max(n_clusters, n_labels)
    confusion = np.zeros((size, size), dtype=np.int64)
    for c, t in zip(cluster_ids, true_labels):
        confusion[c, label_to_idx[t]] += 1

    # Maximize overlap → minimize negative.
    row_ind, col_ind = linear_sum_assignment(-confusion)
    cluster_to_label = {int(r): labels_unique[c] if c < n_labels else labels_unique[0]
                        for r, c in zip(row_ind, col_ind)}
    return [cluster_to_label[c] for c in cluster_ids]


def centroid_cosine_matrix(
    embeddings: np.ndarray, labels: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Compute the cosine similarity matrix between per-class mean embeddings."""
    label_order = sorted(set(labels))
    centroids = np.stack([
        embeddings[np.array(labels) == l].mean(axis=0) for l in label_order
    ])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-12)
    unit = centroids / norms
    return unit @ unit.T, label_order


# ----- Main pipeline (will be implemented in Task 8) ---------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--output-dir", type=Path, default=Path("out"))
    p.add_argument("--model-name", type=str, default="distilroberta-base")
    p.add_argument("--grad-accum-steps", type=int, default=2)
    args = p.parse_args()

    raise NotImplementedError("Pipeline implementation lands in Task 8")


if __name__ == "__main__":
    main()
