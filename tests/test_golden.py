"""Smoke tests for 01_generate_golden.py.

Validates schema, distribution, and class-vocabulary alignment.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "01_generate_golden.py"


def test_script_exists():
    assert SCRIPT.exists(), f"Expected script at {SCRIPT}"


def test_cli_writes_csv(tmp_path):
    out = tmp_path / "golden.csv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()


def test_distribution_and_schema(tmp_path):
    out = tmp_path / "golden.csv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    df = pd.read_csv(out)

    assert list(df.columns) == ["Path", "Size", "Owner", "Permissions", "Label"]
    assert len(df) == 1000

    counts = df["Label"].value_counts().to_dict()
    assert counts == {"Noise": 700, "PII": 100, "PHI": 100, "PCI": 100}


def test_paths_match_class_vocab(tmp_path):
    out = tmp_path / "golden.csv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    df = pd.read_csv(out)

    # At least 80% of each sensitive class should contain a class-relevant token in the path.
    pii_hits = df[df.Label == "PII"].Path.str.contains(
        r"hr|onboarding|payroll|employee|ssn|passport|tax|w2|i9", case=False, regex=True
    )
    phi_hits = df[df.Label == "PHI"].Path.str.contains(
        r"clinic|ehr|patient|lab|imaging|prescription|hipaa|medical", case=False, regex=True
    )
    pci_hits = df[df.Label == "PCI"].Path.str.contains(
        r"finance|payment|transaction|cardholder|merchant|pos|stripe|chargeback", case=False, regex=True
    )
    assert pii_hits.mean() >= 0.8
    assert phi_hits.mean() >= 0.8
    assert pci_hits.mean() >= 0.8


def test_seed_is_deterministic(tmp_path):
    out_a = tmp_path / "a.csv"
    out_b = tmp_path / "b.csv"
    for out in (out_a, out_b):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
        )
        assert result.returncode == 0, result.stderr
    assert out_a.read_bytes() == out_b.read_bytes()


def test_permissions_are_octal_strings(tmp_path):
    out = tmp_path / "golden.csv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    df = pd.read_csv(out)
    # Format: 0oNNN where N in 0-7
    assert df["Permissions"].str.match(r"^0o[0-7]{3,4}$").all()
