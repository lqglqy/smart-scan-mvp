# Smart Scan MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 3-script SSL pipeline that pre-trains `distilroberta-base` on filesystem metadata via masked language modeling and evaluates whether it improves cluster separability of PII/PHI/PCI vs. noise files.

**Architecture:** Three independently-runnable Python scripts: (1) synthetic golden-dataset generator, (2) multithreaded filesystem metadata crawler, (3) MLM continued pre-training on MPS with before/after clustering evaluation against the golden dataset. Each stage's output feeds the next via plain text/CSV files.

**Tech Stack:** Python 3.10+, PyTorch (MPS backend), Hugging Face Transformers + Datasets, scikit-learn, scipy, pandas, matplotlib.

**Reference spec:** `docs/superpowers/specs/2026-04-29-smart-scan-mvp-design.md`

---

## File Structure

| Path | Responsibility |
|------|----------------|
| `requirements.txt` | Pinned dependency versions |
| `README.md` | Setup, run order, expected runtime, how to read results |
| `01_generate_golden.py` | Generate `golden_dataset.csv` with 1000 labeled synthetic metadata rows |
| `02_crawl_metadata.py` | Walk a filesystem root and emit one metadata line per file to `corpus.txt` |
| `03_pretrain_and_validate.py` | MLM continued pre-training on MPS, before/after embedding extraction, K-Means + cosine + scatter evaluation |
| `tests/test_golden.py` | Smoke test: distribution and CSV schema |
| `tests/test_crawler.py` | Smoke test: crawl tmp dir, format regex, exclusion |
| `tests/test_validate_helpers.py` | Unit tests for pure helpers (formatter, mean-pool, hungarian remap) |

Each script is self-contained, has a `main()`, and uses `argparse`. Pure helpers are defined inside the script (no shared module — keeps the scripts independently runnable, which is the user's stated preference).

---

## Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `README.md`
- Create: `.gitignore`
- Create: `tests/__init__.py`

- [ ] **Step 1: Write `requirements.txt`**

```
torch>=2.2
transformers>=4.40
datasets>=2.18
scikit-learn>=1.4
scipy>=1.12
pandas>=2.2
numpy>=1.26
matplotlib>=3.8
tqdm>=4.66
pytest>=8.0
```

- [ ] **Step 2: Write `.gitignore`**

```
.venv/
venv/
__pycache__/
*.pyc
.pytest_cache/
out/
corpus.txt
golden_dataset.csv
*.npy
*.png
.DS_Store
```

- [ ] **Step 3: Write `README.md`**

```markdown
# Smart Scan MVP

Self-supervised metadata pretraining for sensitive-data discovery (PII / PHI / PCI vs. noise).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run order

```bash
# 1. Generate the labeled evaluation set (1000 synthetic samples)
python 01_generate_golden.py --out golden_dataset.csv

# 2. Crawl a filesystem root to build the unlabeled metadata corpus
python 02_crawl_metadata.py /path/to/root --workers 16 --out corpus.txt

# 3. Continued MLM pre-training on MPS + clustering eval (before/after)
python 03_pretrain_and_validate.py \
    --corpus corpus.txt \
    --golden golden_dataset.csv \
    --epochs 3 \
    --batch-size 16 \
    --output-dir ./out
```

## Expected runtime (Apple M-series, 16 GB)

| Stage | Time |
|-------|------|
| Generate golden | <1 s |
| Crawl 100k files | 20–60 s depending on disk |
| MLM 3 epochs over 100k lines | 10–25 min on MPS |
| Embed + cluster 1000 samples | <1 min |

## Reading the results

`out/results.json` contains metrics computed twice — once on off-the-shelf
`distilroberta-base` embeddings, once after MLM continued pre-training:

- `ari` — Adjusted Rand Index between K-Means(k=4) clusters and true labels.
  Higher is better; > 0.3 means meaningful structure, > 0.6 is strong.
- `nmi` — Normalized Mutual Information. Same direction.
- `silhouette_cosine` — cluster compactness/separation. Higher is better.
- `per_class_precision_recall` — after Hungarian remap of clusters→labels.
- `centroid_cosine_matrix` — 4×4 similarity between class-mean embeddings.
  Want low off-diagonal between sensitive↔noise pairs.

`out/scatter_before.png` / `out/scatter_after.png` show the same 1000 points
in PCA-2D, colored by true label. SSL helped if the AFTER plot shows tighter,
more separated clusters than BEFORE.

## Tests

```bash
pytest -v
```

Tests are smoke-level only. They don't validate ML quality.
```

- [ ] **Step 4: Create `tests/__init__.py`**

Empty file — just makes `tests/` a package.

```
```

- [ ] **Step 5: Commit**

```bash
git add requirements.txt README.md .gitignore tests/__init__.py
git commit -m "Scaffold smart-scan-mvp project (requirements, README, gitignore)"
```

---

## Task 2: Golden dataset — write the failing test

**Files:**
- Create: `tests/test_golden.py`

- [ ] **Step 1: Write `tests/test_golden.py`**

```python
"""Smoke tests for 01_generate_golden.py.

Validates schema, distribution, and class-vocabulary alignment.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "01_generate_golden.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("generate_golden", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exists():
    assert SCRIPT.exists(), f"Expected script at {SCRIPT}"


def test_cli_writes_csv(tmp_path):
    out = tmp_path / "golden.csv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()


def test_distribution_and_schema(tmp_path):
    out = tmp_path / "golden.csv"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        check=True,
        cwd=REPO_ROOT,
    )
    df = pd.read_csv(out)

    assert list(df.columns) == ["Path", "Size", "Owner", "Permissions", "Label"]
    assert len(df) == 1000

    counts = df["Label"].value_counts().to_dict()
    assert counts == {"Noise": 700, "PII": 100, "PHI": 100, "PCI": 100}


def test_paths_match_class_vocab(tmp_path):
    out = tmp_path / "golden.csv"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        check=True,
        cwd=REPO_ROOT,
    )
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
        subprocess.run(
            [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
            check=True,
            cwd=REPO_ROOT,
        )
    assert out_a.read_bytes() == out_b.read_bytes()


def test_permissions_are_octal_strings(tmp_path):
    out = tmp_path / "golden.csv"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seed", "42"],
        check=True,
        cwd=REPO_ROOT,
    )
    df = pd.read_csv(out)
    # Format: 0oNNN where N in 0-7
    assert df["Permissions"].str.match(r"^0o[0-7]{3,4}$").all()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_golden.py -v`
Expected: FAIL — `01_generate_golden.py` doesn't exist yet.

- [ ] **Step 3: Commit**

```bash
git add tests/test_golden.py
git commit -m "Add failing tests for golden dataset generator"
```

---

## Task 3: Golden dataset — implement the generator

**Files:**
- Create: `01_generate_golden.py`

- [ ] **Step 1: Write `01_generate_golden.py`**

```python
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
```

- [ ] **Step 2: Run the tests to verify they pass**

Run: `pytest tests/test_golden.py -v`
Expected: 6 tests pass.

- [ ] **Step 3: Smoke-run the script**

Run: `python 01_generate_golden.py --out /tmp/golden.csv && head -5 /tmp/golden.csv && wc -l /tmp/golden.csv`
Expected: header + 1000 rows (1001 lines total).

- [ ] **Step 4: Commit**

```bash
git add 01_generate_golden.py
git commit -m "Implement synthetic golden dataset generator"
```

---

## Task 4: Crawler — write the failing test

**Files:**
- Create: `tests/test_crawler.py`

- [ ] **Step 1: Write `tests/test_crawler.py`**

```python
"""Smoke tests for 02_crawl_metadata.py.

Builds a tiny temp directory tree and asserts the crawler's output format,
exclusion handling, and resilience to permission errors.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "02_crawl_metadata.py"

LINE_RE = re.compile(
    r"^Path: (?P<path>.+) \| Size: (?P<size>\d+) \| Owner: (?P<owner>\S+) \| Perms: 0o[0-7]+$"
)


@pytest.fixture
def sample_tree(tmp_path: Path) -> Path:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "file1.txt").write_text("hello")
    (tmp_path / "a" / "file2.log").write_text("world\nworld")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "binary.bin").write_bytes(b"\x00" * 256)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "should_be_skipped.js").write_text("nope")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")
    return tmp_path


def test_script_exists():
    assert SCRIPT.exists()


def test_basic_crawl_format(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(sample_tree), "--out", str(out), "--workers", "2"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    lines = out.read_text().strip().splitlines()
    assert len(lines) >= 3  # at least file1.txt, file2.log, binary.bin
    for line in lines:
        assert LINE_RE.match(line), f"Bad format: {line!r}"


def test_default_excludes_node_modules_and_git(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(sample_tree), "--out", str(out), "--workers", "2"],
        check=True,
        cwd=REPO_ROOT,
    )
    text = out.read_text()
    assert "node_modules" not in text
    assert "/.git/" not in text


def test_custom_exclude(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    subprocess.run(
        [
            sys.executable, str(SCRIPT), str(sample_tree),
            "--out", str(out), "--workers", "2",
            "--exclude", "*.log",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    text = out.read_text()
    assert "file2.log" not in text
    assert "file1.txt" in text


def test_max_files_limit(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    subprocess.run(
        [
            sys.executable, str(SCRIPT), str(sample_tree),
            "--out", str(out), "--workers", "2", "--max-files", "2",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    lines = [l for l in out.read_text().splitlines() if l]
    assert len(lines) == 2


def test_nonexistent_root_exits_nonzero(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path / "does_not_exist"), "--out", str(tmp_path / "x")],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode != 0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_crawler.py -v`
Expected: FAIL — `02_crawl_metadata.py` doesn't exist yet.

- [ ] **Step 3: Commit**

```bash
git add tests/test_crawler.py
git commit -m "Add failing tests for metadata crawler"
```

---

## Task 5: Crawler — implement the multithreaded walker

**Files:**
- Create: `02_crawl_metadata.py`

- [ ] **Step 1: Write `02_crawl_metadata.py`**

```python
"""Crawl a filesystem and emit one metadata line per file.

Output line format:
    Path: <abs-path> | Size: <bytes> | Owner: <user> | Perms: 0o<mode>

Architecture: a single producer thread walks directories with os.scandir
(I/O-bound, releases the GIL during stat). A pool of worker threads pulls
file paths off a bounded queue, calls os.stat + pwd.getpwuid, formats lines,
and pushes them to a results queue. A single writer thread drains the
results queue to disk to keep writes serialized and line-buffered.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import pwd
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_EXCLUDES = [
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "Library/Caches",
    ".cache",
]

SENTINEL = None  # signals "no more work" on queues


def _matches_any(name_or_path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name_or_path, p) for p in patterns)


def _format_line(path: str, st: os.stat_result) -> str:
    try:
        owner = pwd.getpwuid(st.st_uid).pw_name
    except KeyError:
        owner = str(st.st_uid)
    perms = oct(st.st_mode & 0o7777)  # e.g. "0o644"
    return f"Path: {path} | Size: {st.st_size} | Owner: {owner} | Perms: {perms}"


def _walk(
    root: Path,
    excludes: list[str],
    work_q: "queue.Queue[str | None]",
    stop_event: threading.Event,
    max_files: int | None,
) -> int:
    """Producer: walk the tree and push file paths onto work_q. Returns count enqueued."""
    enqueued = 0
    stack: list[Path] = [root]
    while stack and not stop_event.is_set():
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if stop_event.is_set():
                        break
                    name = entry.name
                    full_path = entry.path
                    # Exclude by base name OR by relative-path glob
                    if _matches_any(name, excludes) or _matches_any(full_path, excludes):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(full_path))
                        elif entry.is_file(follow_symlinks=False):
                            work_q.put(full_path)
                            enqueued += 1
                            if max_files is not None and enqueued >= max_files:
                                stop_event.set()
                                return enqueued
                    except OSError as e:
                        print(f"[skip] {full_path}: {e}", file=sys.stderr)
        except (PermissionError, FileNotFoundError, OSError) as e:
            print(f"[skip-dir] {d}: {e}", file=sys.stderr)
    return enqueued


def _process(path: str, results_q: "queue.Queue[str | None]", error_count: list[int]) -> None:
    try:
        st = os.stat(path, follow_symlinks=False)
        results_q.put(_format_line(path, st))
    except (PermissionError, FileNotFoundError, OSError) as e:
        error_count[0] += 1
        print(f"[skip] {path}: {e}", file=sys.stderr)


def _writer(out_path: Path, results_q: "queue.Queue[str | None]", written: list[int]) -> None:
    with out_path.open("w", buffering=1) as fh:  # line-buffered
        while True:
            item = results_q.get()
            if item is SENTINEL:
                return
            fh.write(item + "\n")
            written[0] += 1
            if written[0] % 5000 == 0:
                print(f"[progress] wrote {written[0]} lines", file=sys.stderr)


def crawl(
    root: Path,
    out: Path,
    workers: int,
    excludes: list[str],
    max_files: int | None,
) -> tuple[int, int]:
    work_q: "queue.Queue[str | None]" = queue.Queue(maxsize=10_000)
    results_q: "queue.Queue[str | None]" = queue.Queue(maxsize=10_000)
    stop_event = threading.Event()
    error_count = [0]
    written = [0]

    writer_thread = threading.Thread(target=_writer, args=(out, results_q, written), daemon=True)
    writer_thread.start()

    def consumer():
        while True:
            path = work_q.get()
            if path is SENTINEL:
                return
            _process(path, results_q, error_count)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(consumer) for _ in range(workers)]
        enqueued = _walk(root, excludes, work_q, stop_event, max_files)
        # Signal consumers to stop, then wait for them.
        for _ in range(workers):
            work_q.put(SENTINEL)
        for f in futs:
            f.result()

    # All workers done → close writer.
    results_q.put(SENTINEL)
    writer_thread.join()
    return written[0], error_count[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Filesystem root to crawl")
    p.add_argument("--out", type=Path, default=Path("corpus.txt"))
    p.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 4) * 4))
    p.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Exclude patterns (fnmatch). Repeatable. Adds to defaults.",
    )
    p.add_argument("--max-files", type=int, default=None, help="Stop after N files (for testing)")
    args = p.parse_args()

    if not args.root.exists():
        print(f"error: root path does not exist: {args.root}", file=sys.stderr)
        sys.exit(2)

    excludes = list(DEFAULT_EXCLUDES)
    if args.exclude:
        excludes.extend(args.exclude)

    written, errors = crawl(
        root=args.root.resolve(),
        out=args.out,
        workers=args.workers,
        excludes=excludes,
        max_files=args.max_files,
    )
    print(f"Done. Wrote {written} lines, skipped {errors} files due to errors.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the tests to verify they pass**

Run: `pytest tests/test_crawler.py -v`
Expected: 5 tests pass.

- [ ] **Step 3: Smoke-run on a small dir**

Run: `python 02_crawl_metadata.py /usr/include --out /tmp/corpus.txt --workers 8 --max-files 200 && wc -l /tmp/corpus.txt && head -3 /tmp/corpus.txt`
Expected: 200 lines, each matching the format.

- [ ] **Step 4: Commit**

```bash
git add 02_crawl_metadata.py
git commit -m "Implement multithreaded filesystem metadata crawler"
```

---

## Task 6: Validate-script helpers — write the failing test

**Files:**
- Create: `tests/test_validate_helpers.py`

This task tests the **pure helpers** in `03_pretrain_and_validate.py` so we don't have to spin up an LLM in unit tests. The helpers are: `format_metadata_line`, `mean_pool`, `hungarian_remap`, `centroid_cosine_matrix`.

- [ ] **Step 1: Write `tests/test_validate_helpers.py`**

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_validate_helpers.py -v`
Expected: FAIL — script doesn't exist yet.

- [ ] **Step 3: Commit**

```bash
git add tests/test_validate_helpers.py
git commit -m "Add failing helper tests for validation script"
```

---

## Task 7: Validate-script — implement helpers + skeleton

**Files:**
- Create: `03_pretrain_and_validate.py`

This task adds the helpers and a CLI skeleton, so the helper tests pass. The actual model/training/eval code goes in the next task and runs end-to-end.

- [ ] **Step 1: Write `03_pretrain_and_validate.py`** (skeleton + helpers only)

```python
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
```

- [ ] **Step 2: Run the helper tests to verify they pass**

Run: `pytest tests/test_validate_helpers.py -v`
Expected: 5 tests pass.

- [ ] **Step 3: Commit**

```bash
git add 03_pretrain_and_validate.py
git commit -m "Add helpers and CLI skeleton for validate script"
```

---

## Task 8: Validate-script — implement the full MPS pipeline

**Files:**
- Modify: `03_pretrain_and_validate.py` (replace `main()` body)

- [ ] **Step 1: Replace the `main()` body in `03_pretrain_and_validate.py`**

Replace the entire `def main()` block (everything from `def main()` through the `raise NotImplementedError(...)` line) with the implementation below. Keep all the helpers above it untouched.

```python
def _device() -> "torch.device":
    import torch
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    print("[warn] MPS unavailable, falling back to CPU.", flush=True)
    return torch.device("cpu")


def _embed_texts(texts: list[str], tokenizer, model, device, batch_size: int, max_seq_len: int) -> np.ndarray:
    """Forward pass + mean-pool. Returns (N, D) numpy array on CPU."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            ).to(device)
            res = model(**enc, output_hidden_states=False, return_dict=True)
            # For RobertaForMaskedLM, the encoder outputs are inside .roberta.
            # Easier: re-run via the base encoder.
            hidden = model.roberta(**enc).last_hidden_state  # (B, T, D)
            mask = enc["attention_mask"]
            pooled = mean_pool(
                hidden.detach().to("cpu").numpy(),
                mask.detach().to("cpu").numpy(),
            )
            out.append(pooled)
    return np.concatenate(out, axis=0)


def _evaluate(embeddings: np.ndarray, labels: list[str]) -> dict:
    """Run K-Means(k=4), Hungarian remap, compute ARI/NMI/silhouette + per-class P/R + centroid cosine matrix."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        silhouette_score,
        precision_recall_fscore_support,
    )

    km = KMeans(n_clusters=4, n_init=20, random_state=0)
    cluster_ids = km.fit_predict(embeddings).tolist()
    remapped = hungarian_remap(cluster_ids, labels)

    ari = adjusted_rand_score(labels, remapped)
    nmi = normalized_mutual_info_score(labels, remapped)
    sil = float(silhouette_score(embeddings, cluster_ids, metric="cosine"))

    label_order = sorted(set(labels))
    p, r, f1, support = precision_recall_fscore_support(
        labels, remapped, labels=label_order, zero_division=0
    )
    per_class = {
        l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(support[i])}
        for i, l in enumerate(label_order)
    }

    matrix, label_order_2 = centroid_cosine_matrix(embeddings, labels)
    return {
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette_cosine": sil,
        "per_class": per_class,
        "centroid_cosine_matrix": {
            "labels": label_order_2,
            "matrix": matrix.tolist(),
        },
    }


def _scatter_2d(embeddings: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt

    pts = PCA(n_components=2, random_state=0).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(7, 6))
    label_order = sorted(set(labels))
    colors = {"PII": "tab:red", "PHI": "tab:purple", "PCI": "tab:orange", "Noise": "tab:gray"}
    for l in label_order:
        m = np.array(labels) == l
        ax.scatter(pts[m, 0], pts[m, 1], s=10, alpha=0.7, label=l,
                   c=colors.get(l, None))
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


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

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports so the helpers can be tested without these heavy deps installed.
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForMaskedLM,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    from datasets import load_dataset

    device = _device()
    print(f"[device] {device}", flush=True)

    # 1. Load golden dataset and build the metadata strings.
    df = pd.read_csv(args.golden)
    golden_texts = [format_metadata_line(r) for r in df.to_dict(orient="records")]
    golden_labels = df["Label"].tolist()

    # 2. Baseline embeddings (BEFORE).
    print("[step] baseline embeddings (off-the-shelf model)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForMaskedLM.from_pretrained(args.model_name).to(device)
    emb_before = _embed_texts(
        golden_texts, tokenizer, model, device,
        batch_size=args.batch_size, max_seq_len=args.max_seq_len,
    )
    np.save(args.output_dir / "embeddings_before.npy", emb_before)
    metrics_before = _evaluate(emb_before, golden_labels)
    _scatter_2d(emb_before, golden_labels,
                args.output_dir / "scatter_before.png",
                "BEFORE: distilroberta-base (off-the-shelf)")

    # 3. MLM continued pre-training.
    print(f"[step] MLM pre-training for {args.epochs} epochs", flush=True)
    ds = load_dataset("text", data_files={"train": str(args.corpus)})

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_seq_len)

    ds_tok = ds.map(tokenize, batched=True, remove_columns=["text"])

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "mlm_run"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.06,
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        use_mps_device=(device.type == "mps"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        data_collator=collator,
        tokenizer=tokenizer,
    )
    trainer.train()

    final_dir = args.output_dir / "mlm_finetuned"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    # 4. Post-training embeddings (AFTER).
    print("[step] post-training embeddings", flush=True)
    model_after = AutoModelForMaskedLM.from_pretrained(str(final_dir)).to(device)
    emb_after = _embed_texts(
        golden_texts, tokenizer, model_after, device,
        batch_size=args.batch_size, max_seq_len=args.max_seq_len,
    )
    np.save(args.output_dir / "embeddings_after.npy", emb_after)
    metrics_after = _evaluate(emb_after, golden_labels)
    _scatter_2d(emb_after, golden_labels,
                args.output_dir / "scatter_after.png",
                "AFTER: distilroberta-base + MLM on metadata")

    # 5. Side-by-side report.
    results = {"before": metrics_before, "after": metrics_after,
               "config": {k: (str(v) if isinstance(v, Path) else v)
                          for k, v in vars(args).items()}}
    with (args.output_dir / "results.json").open("w") as fh:
        json.dump(results, fh, indent=2)

    print("\n=== Clustering quality (golden 1000) ===")
    print(f"{'metric':<22} {'BEFORE':>10} {'AFTER':>10}   delta")
    for k in ("ari", "nmi", "silhouette_cosine"):
        b, a = metrics_before[k], metrics_after[k]
        print(f"{k:<22} {b:>10.4f} {a:>10.4f}   {a - b:+.4f}")

    print("\nPer-class P / R / F1 (AFTER):")
    for l, m in metrics_after["per_class"].items():
        print(f"  {l:<6} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  n={m['support']}")

    print(f"\nResults written to {args.output_dir}/results.json")
```

Note: `use_mps_device` is the legacy switch in some `transformers` versions; in modern versions, `Trainer` auto-detects MPS when the model is on it. It's harmless to leave the flag — newer Transformers ignores it with a deprecation warning, older ones honor it. If your installed version errors on the kwarg, remove that line.

- [ ] **Step 2: Run helper tests to confirm nothing regressed**

Run: `pytest tests/test_validate_helpers.py -v`
Expected: 5 tests still pass.

- [ ] **Step 3: Run the script end-to-end on a tiny smoke configuration**

This is the integration smoke. Use the tiny corpus you already produced in Task 5.

```bash
python 01_generate_golden.py --out /tmp/golden.csv
python 03_pretrain_and_validate.py \
    --corpus /tmp/corpus.txt \
    --golden /tmp/golden.csv \
    --epochs 1 \
    --batch-size 8 \
    --output-dir /tmp/smartscan_smoke
```

Expected:
- `[device] mps` (or `cpu` with a warning)
- `[step] baseline embeddings ...`
- Trainer log lines for one epoch
- `[step] post-training embeddings ...`
- A side-by-side table of ARI/NMI/silhouette
- Files in `/tmp/smartscan_smoke/`: `embeddings_before.npy`, `embeddings_after.npy`, `scatter_before.png`, `scatter_after.png`, `results.json`, `mlm_finetuned/`.

If the run errors on the `use_mps_device` kwarg, remove that line from `TrainingArguments` and re-run.

- [ ] **Step 4: Commit**

```bash
git add 03_pretrain_and_validate.py
git commit -m "Implement MPS MLM pretraining + before/after clustering eval"
```

---

## Task 9: Final integration check + plan completion

- [ ] **Step 1: Run the full test suite**

Run: `pytest -v`
Expected: all tests in `tests/test_golden.py`, `tests/test_crawler.py`, `tests/test_validate_helpers.py` pass.

- [ ] **Step 2: Confirm directory shape**

Run: `ls -la /Users/victor/smart-scan-mvp/`
Expected: `01_generate_golden.py`, `02_crawl_metadata.py`, `03_pretrain_and_validate.py`, `requirements.txt`, `README.md`, `.gitignore`, `tests/`, `docs/`.

- [ ] **Step 3: Final commit (only if anything else changed)**

```bash
git status
# If clean: nothing to commit. Otherwise:
git add -A
git commit -m "Tidy after integration check"
```

- [ ] **Step 4: Verify git log**

Run: `git log --oneline`
Expected: roughly one commit per task above, in order.

---

## Self-Review Notes

**Spec coverage check:**
- §4.1 Golden dataset → Tasks 2–3 ✓
- §4.2 Crawler → Tasks 4–5 ✓
- §4.3 Pretrain + validate (device setup, before, MLM, after, evaluation, scatter) → Tasks 6–8 ✓
- §5 Data flow → enforced via the script CLIs and README run order ✓
- §7 Testing strategy (smoke + helpers, no formal pytest framework gate) → Tasks 2, 4, 6 ✓
- §8 Dependencies → Task 1 ✓
- §9 README → Task 1 ✓

**Placeholder scan:** No "TBD" / "TODO" / "implement later" outside the deliberately-stubbed Task 7 skeleton, which is replaced wholesale in Task 8.

**Type/name consistency:** Helpers are defined once in Task 7 and used in Task 8 with the same signatures (`format_metadata_line`, `mean_pool`, `hungarian_remap`, `centroid_cosine_matrix`). CSV columns match between Task 3 (writer) and Task 8 (reader): `Path, Size, Owner, Permissions, Label`. Crawler line format matches `format_metadata_line` output (`Perms:` not `Permissions:`).

**Ambiguity check:** The `use_mps_device` kwarg note in Task 8 is the only place with conditional behavior, and the fallback (delete the line) is explicit.
