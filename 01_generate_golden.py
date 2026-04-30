"""Generate a synthetic 1000-sample golden evaluation dataset.

Distribution: 100 PII, 100 PHI, 100 PCI, 700 Noise.
Output CSV columns: Path, Size, Owner, Permissions, Label.

The paths are entirely synthetic — nothing is created on disk.
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path


# --- Class vocabularies --------------------------------------------------------

PII_DIRS = ["hr", "onboarding", "payroll", "employees", "personnel", "benefits"]
PII_FILES = [
    "pii_list.xlsx",
    "ssn_export.csv",
    "passport_scans.zip",
    "tax_return_2024.pdf",
    "w2_2024.pdf",
    "i9_forms.pdf",
    "employee_directory.csv",
    "new_hire_packet.docx",
]

PHI_DIRS = ["clinic", "ehr", "records", "patients", "imaging", "prescriptions", "labs"]
PHI_FILES = [
    "patient_001.pdf",
    "lab_results_2024-Q1.csv",
    "mri_scan_42.dcm",
    "rx_history.json",
    "hipaa_disclosure.pdf",
    "medical_chart.docx",
    "discharge_summary.pdf",
]

PCI_DIRS = ["finance", "payments", "billing", "merchant", "pos", "transactions"]
PCI_FILES = [
    "transactions.json",
    "cardholder_data.csv",
    "stripe_export_2024.csv",
    "chargebacks_q1.xlsx",
    "pos_log.txt",
    "merchant_settlement.pdf",
    "pan_dump.csv",
]

NOISE_DIRS = [
    "Library/Caches",
    "node_modules/lodash",
    "node_modules/react",
    "build/intermediates",
    "dist",
    "var/log",
    "tmp",
    "Documents",
    "Downloads",
    "Code/project/src",
    "Code/project/vendor",
    ".cache",
    "Applications",
]
NOISE_FILES = [
    "index.js",
    "package.json",
    "README.md",
    "system.log",
    "debug.log",
    "thumb.png",
    "screenshot.png",
    "notes.txt",
    "main.py",
    ".DS_Store",
    "Cargo.lock",
    "yarn.lock",
    "config.yaml",
    "favicon.ico",
]

ROOT_PREFIXES = ["/Users/jdoe", "/Users/asmith", "/srv", "/var", "/opt", "/home/postgres"]
OWNERS = ["jdoe", "asmith", "victor", "root", "www-data", "postgres", "_spotlight"]


@dataclass
class ClassSpec:
    label: str
    dirs: list[str]
    files: list[str]
    size_lognormal_mu: float   # mean of log(size in bytes)
    size_lognormal_sigma: float
    perm_choices: list[str]


CLASS_SPECS = {
    "PII": ClassSpec(
        label="PII",
        dirs=PII_DIRS,
        files=PII_FILES,
        size_lognormal_mu=11.0,    # ~60 KB median
        size_lognormal_sigma=1.5,
        perm_choices=["0o600", "0o640", "0o644"],
    ),
    "PHI": ClassSpec(
        label="PHI",
        dirs=PHI_DIRS,
        files=PHI_FILES,
        size_lognormal_mu=14.0,    # ~1.2 MB median, PHI files (PDFs, DICOM) are larger
        size_lognormal_sigma=1.8,
        perm_choices=["0o600", "0o640"],
    ),
    "PCI": ClassSpec(
        label="PCI",
        dirs=PCI_DIRS,
        files=PCI_FILES,
        size_lognormal_mu=12.0,
        size_lognormal_sigma=1.6,
        perm_choices=["0o600", "0o640"],
    ),
    "Noise": ClassSpec(
        label="Noise",
        dirs=NOISE_DIRS,
        files=NOISE_FILES,
        size_lognormal_mu=9.0,     # ~8 KB median; logs/configs are small, but the long tail covers binaries
        size_lognormal_sigma=2.5,
        perm_choices=["0o644", "0o755", "0o600", "0o664"],
    ),
}


def sample_row(rng: random.Random, spec: ClassSpec) -> dict:
    prefix = rng.choice(ROOT_PREFIXES)
    directory = rng.choice(spec.dirs)
    filename = rng.choice(spec.files)
    # Add an optional sub-segment to vary paths
    sub = rng.choice(["", f"/{rng.randint(2020, 2024)}", f"/dept_{rng.randint(1, 9)}", f"/v{rng.randint(1, 5)}"])
    path = f"{prefix}/{directory}{sub}/{filename}"

    size = int(rng.lognormvariate(spec.size_lognormal_mu, spec.size_lognormal_sigma))
    size = max(size, 1)  # never zero

    owner = rng.choice(OWNERS)
    perms = rng.choice(spec.perm_choices)

    return {
        "Path": path,
        "Size": size,
        "Owner": owner,
        "Permissions": perms,
        "Label": spec.label,
    }


def generate(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    counts = {"PII": 100, "PHI": 100, "PCI": 100, "Noise": 700}
    for label, n in counts.items():
        spec = CLASS_SPECS[label]
        for _ in range(n):
            rows.append(sample_row(rng, spec))
    rng.shuffle(rows)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("golden_dataset.csv"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rows = generate(args.seed)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Path", "Size", "Owner", "Permissions", "Label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
