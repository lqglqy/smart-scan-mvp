"""Unit tests for pure helpers in 03_pretrain_and_validate.py.

Avoids loading any model — tests only deterministic numeric/text utilities.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "03_pretrain_and_validate.py"


def _load():
    spec = importlib.util.spec_from_file_location("validate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exists():
    assert SCRIPT.exists()


def test_format_metadata_line_matches_corpus_format():
    m = _load()
    row = {"Path": "/a/b.pdf", "Size": 1234, "Owner": "victor", "Permissions": "0o644"}
    line = m.format_metadata_line(row)
    assert line == "Path: /a/b.pdf | Size: 1234 | Owner: victor | Perms: 0o644"


def test_mean_pool_masks_padding():
    m = _load()
    # Two sequences of length 3 (hidden dim 2), with attention masks.
    hidden = np.array([
        [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]],   # last token is padding
        [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
    ])
    mask = np.array([
        [1, 1, 0],
        [1, 1, 1],
    ])
    pooled = m.mean_pool(hidden, mask)
    assert pooled.shape == (2, 2)
    np.testing.assert_allclose(pooled[0], [2.0, 3.0])
    np.testing.assert_allclose(pooled[1], [30.0, 40.0])


def test_hungarian_remap_recovers_perfect_clustering():
    m = _load()
    # True labels are {A, B, C}; clusters are integers but in shuffled order.
    true_labels = ["A", "A", "B", "B", "C", "C"]
    cluster_ids = [2, 2, 0, 0, 1, 1]
    remapped = m.hungarian_remap(cluster_ids, true_labels)
    assert remapped == ["A", "A", "B", "B", "C", "C"]


def test_centroid_cosine_matrix_identity_for_orthogonal_classes():
    m = _load()
    # Two classes with orthogonal centroids → off-diagonal = 0, diagonal = 1.
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = ["X", "X", "Y", "Y"]
    matrix, label_order = m.centroid_cosine_matrix(embeddings, labels)
    assert label_order == ["X", "Y"]
    np.testing.assert_allclose(matrix, [[1.0, 0.0], [0.0, 1.0]], atol=1e-7)
