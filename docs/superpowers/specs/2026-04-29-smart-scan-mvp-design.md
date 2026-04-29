# Smart Scan MVP — Design

**Date:** 2026-04-29
**Status:** Draft for review
**Target hardware:** Apple Silicon Mac (16 GB unified memory), macOS, MPS-capable PyTorch

## 1. Goal

Build a self-supervised metadata-pretraining MVP that demonstrates whether continued MLM pre-training of `distilroberta-base` on filesystem metadata strings improves the separability of three sensitive-data categories (PII, PHI, PCI) from generic noise files in the embedding space.

The MVP is composed of three Python scripts forming a single pipeline:

1. **Synthetic golden dataset generator** — produces 1,000 labeled samples used as a held-out evaluation set.
2. **Filesystem metadata crawler** — produces an unlabeled metadata corpus from a real filesystem.
3. **MLM pre-training + clustering evaluation** — fine-tunes `distilroberta-base` on the corpus via masked language modeling, then evaluates clustering quality on the golden dataset both *before* and *after* pre-training.

## 2. Non-Goals

- Reading file contents. The system operates strictly on metadata.
- Production-grade classifier. Output is an embedding model + clustering metrics, not a deployed scanner.
- Cross-platform support beyond Apple Silicon macOS. (Code is portable Python; runtime tuning targets MPS.)
- Real PII/PHI/PCI detection accuracy guarantees. The validation answers a research question ("does SSL on metadata produce semantic clustering?"), not a compliance question.

## 3. Repository Layout

```
smart-scan-mvp/
├── 01_generate_golden.py         # Task 1
├── 02_crawl_metadata.py          # Task 2
├── 03_pretrain_and_validate.py   # Task 3
├── requirements.txt
├── README.md
└── docs/superpowers/specs/2026-04-29-smart-scan-mvp-design.md  # this file
```

Each script is independently runnable and produces a well-defined artifact, so the user can re-run individual stages.

## 4. Component Designs

### 4.1 `01_generate_golden.py` — Synthetic Golden Dataset

**Output:** `golden_dataset.csv` with columns `Path, Size, Owner, Permissions, Label`.

**Distribution:**
| Label | Count | Example Path |
|-------|-------|--------------|
| PII   | 100   | `/hr/onboarding/pii_list.xlsx`, `/Users/jdoe/Documents/tax_return_2024.pdf` |
| PHI   | 100   | `/clinic/records/patient_001.pdf`, `/srv/ehr/lab_results/2024-Q1.csv` |
| PCI   | 100   | `/finance/payments/transactions.json`, `/var/exports/cardholder_data.csv` |
| Noise | 700   | `/var/log/system.log`, `/Users/jdoe/Code/project/node_modules/lodash/index.js`, `/tmp/ffXXXXX` |

**Path templates per class** are seeded with vocabulary that mimics real enterprise/personal structures:
- **PII vocab:** `hr`, `onboarding`, `payroll`, `employees`, `ssn`, `passport`, `tax`, `i9`, `w2`.
- **PHI vocab:** `clinic`, `ehr`, `patient`, `lab_results`, `imaging`, `prescriptions`, `hipaa`, `medical`.
- **PCI vocab:** `finance`, `payments`, `transactions`, `cardholder`, `merchant`, `pos`, `stripe`, `chargebacks`.
- **Noise vocab:** `cache`, `tmp`, `node_modules`, `build`, `dist`, `log`, `Library`, `vendor`, plus generic doc names.

**Field generation:**
- `Size`: log-normal-distributed bytes, scaled by class (PHI PDFs larger, logs smaller, etc.).
- `Owner`: drawn from a small pool of plausible usernames (`victor`, `jdoe`, `root`, `www-data`, `postgres`).
- `Permissions`: octal strings (`0o644`, `0o600` for sensitive, `0o755` for executables, etc.).

**No filesystem writes.** The script only emits the CSV. Synthetic paths are never created on disk.

**Determinism:** `--seed` flag (default 42) so the golden set is reproducible.

### 4.2 `02_crawl_metadata.py` — Filesystem Metadata Crawler

**Invocation:**
```
python 02_crawl_metadata.py <root> [--workers N] [--out corpus.txt] [--exclude PATTERN ...] [--max-files N]
```

**Output line format (one per file):**
```
Path: /absolute/path/to/file | Size: 1234 | Owner: victor | Perms: 0o644
```

**Implementation:**
- **Walking strategy:** producer/consumer with `os.scandir`. A single producer thread walks directories (cheap, I/O-bound on metadata only) and pushes file paths into a bounded `queue.Queue`. A pool of worker threads (`ThreadPoolExecutor`, default `min(32, os.cpu_count() * 4)`) pops paths, calls `os.stat`, resolves owner via `pwd.getpwuid`, formats the line, and writes to a thread-safe output buffer.
- **Reasoning:** the bottleneck is per-file `stat()` syscalls (kernel-bound, releases GIL), so threads beat processes here. Spinning multiple producers risks duplicate work and contention.
- **Resilience:**
  - `follow_symlinks=False` everywhere.
  - Catch `PermissionError`, `FileNotFoundError`, `OSError` per file; log to stderr and skip.
  - Default exclude patterns: `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, `Library/Caches`. User can override via `--exclude`.
- **Backpressure:** bounded queue (`maxsize=10000`) so the producer doesn't run away and exhaust memory on huge trees.
- **Output:** single lock-protected writer thread drains a results queue and writes line-buffered to the output file. Avoids interleaved writes without per-thread buffers.
- **Progress:** print a count every N files to stderr.

**Memory footprint target:** O(queue + small per-thread state). Should handle 1M+ files without exceeding a few hundred MB.

### 4.3 `03_pretrain_and_validate.py` — MLM Pre-training + Clustering Evaluation

**Invocation:**
```
python 03_pretrain_and_validate.py \
  --corpus corpus.txt \
  --golden golden_dataset.csv \
  --epochs 3 \
  --batch-size 16 \
  --output-dir ./out
```

**Pipeline phases:**

1. **Device setup**
   - Explicit check: `torch.backends.mps.is_available()` and `torch.backends.mps.is_built()`.
   - Set `device = torch.device("mps")`. Fall back to CPU with a warning if unavailable.
   - Disable MPS fp16 (`fp16=False`, `bf16=False`); MPS half-precision is unreliable in current PyTorch.

2. **Baseline embeddings (BEFORE pre-training)**
   - Load `distilroberta-base` tokenizer and model.
   - For each golden-dataset row, build the metadata string in the **exact same format as the corpus**: `Path: {Path} | Size: {Size} | Owner: {Owner} | Perms: {Permissions}`. (Note the CSV column is `Permissions` but the formatted string uses `Perms` to match the crawler output.)
   - Forward pass with `model.eval()` and `torch.no_grad()`; mean-pool last hidden states (masking out padding tokens).
   - Save embeddings as `out/embeddings_before.npy`.

3. **MLM continued pre-training**
   - Load corpus via `datasets.load_dataset("text", data_files=corpus.txt)`.
   - Tokenize with `max_length=128`, `truncation=True`, `padding=False` (let the collator pad dynamically).
   - `DataCollatorForLanguageModeling(mlm=True, mlm_probability=0.15)` for on-the-fly masking.
   - `Trainer` with:
     - `num_train_epochs=3` (overridable)
     - `per_device_train_batch_size=16`
     - `gradient_accumulation_steps=2` (effective batch 32)
     - `learning_rate=5e-5`
     - `warmup_ratio=0.06`
     - `fp16=False`, `bf16=False`
     - `dataloader_num_workers=0` (MPS + multi-worker dataloaders are fragile)
     - `save_strategy="epoch"`, `save_total_limit=1`
     - `logging_steps=50`
     - `report_to="none"`
   - Save final model to `out/mlm_finetuned/`.

4. **Post-training embeddings (AFTER pre-training)**
   - Reload the fine-tuned model.
   - Re-embed the golden 1000 samples identically.
   - Save as `out/embeddings_after.npy`.

5. **Clustering evaluation (run for both BEFORE and AFTER)**
   - **Cosine similarity matrix between class centroids:** mean-pool embeddings per class label (4 centroids), compute 4×4 cosine matrix; ideal pattern is high diagonal, low off-diagonal between sensitive↔noise pairs.
   - **K-Means with k=4** on the embeddings; map predicted clusters to true labels via Hungarian assignment (`scipy.optimize.linear_sum_assignment` over a confusion matrix).
   - **Metrics:** Adjusted Rand Index, Normalized Mutual Information, silhouette score (cosine), per-class precision/recall after cluster→label assignment.
   - **2D visualization:** PCA-to-2D scatter plot (`out/scatter_before.png`, `out/scatter_after.png`), colored by true label.
   - **Report:** print a side-by-side summary table to stdout and write `out/results.json` with all metrics.

**Memory footprint considerations (16 GB Mac mini target):**
- Model: `distilroberta-base` ≈ 82M params ≈ 330 MB in fp32.
- Optimizer (AdamW) ≈ 2× model size ≈ 660 MB.
- Activations at seq_len=128, batch=16: well under 1 GB.
- Tokenized corpus stays on disk via `datasets` memory-mapping; we don't load it all into RAM.
- Estimated peak RAM during training: 3–5 GB. Comfortable on 16 GB; tight but viable on 8 GB if user lowers batch_size to 8.

## 5. Data Flow

```
+------------------------+        +-------------------------+
| 01_generate_golden.py  |        | 02_crawl_metadata.py    |
|   (synthetic, no FS)   |        |   (real filesystem)     |
+-----------+------------+        +------------+------------+
            |                                  |
            v                                  v
   golden_dataset.csv                    corpus.txt
            |                                  |
            +--------------+-------------------+
                           |
                           v
              +-------------------------+
              | 03_pretrain_and_        |
              |   validate.py (MPS)     |
              +-----------+-------------+
                          |
        +-----------------+-----------------+
        |                                   |
embeddings_before.npy             embeddings_after.npy
        |                                   |
        +-----------------+-----------------+
                          |
                          v
              results.json + scatter PNGs
```

## 6. Error Handling Strategy

- **Crawler:** swallow per-file errors, count and report at end. Fatal only if root path doesn't exist.
- **Trainer:** if MPS unavailable, warn and use CPU (still works, just slower). If OOM during MLM, instruct user to lower `--batch-size`.
- **Validator:** if K-Means fails to converge (very unlikely at this scale), fall back to `n_init=20` retry. Report metrics even if some clusters are empty.

## 7. Testing Strategy

This is an MVP/research script, not a long-lived service. Testing focus:
- **Smoke test for each script** — run end-to-end on a tiny sample (golden_dataset with 40 rows, corpus with 200 lines, 1 epoch) to confirm the pipeline executes and produces expected artifacts.
- **Unit-style assertion in script 1**: verify the CSV has exactly 1000 rows and the 100/100/100/700 distribution.
- **Crawler sanity check**: run on a small known directory and assert at least one line emitted, format matches regex.
- **No formal pytest suite** — overkill for a 3-script MVP. README documents the smoke commands.

## 8. Dependencies (`requirements.txt`)

```
torch>=2.2          # MPS support is mature from 2.1+
transformers>=4.40
datasets>=2.18
scikit-learn>=1.4
scipy>=1.12
pandas>=2.2
numpy>=1.26
matplotlib>=3.8
tqdm>=4.66
```

## 9. README Contents

The README will include:
- One-line setup (`python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`).
- Run commands for each of the three scripts in order.
- Expected runtime on M-series hardware (rough: crawl ~30s for 100k files; MLM ~10–20 min for 3 epochs on a 100k-line corpus).
- Interpretation guide for `results.json` (what "ARI improved from 0.12 to 0.41" means).

## 10. Open Questions / Risks

- **Risk:** MLM on filesystem paths may not produce meaningful improvement over off-the-shelf embeddings, because path tokens are noisy and short. The before/after comparison is precisely how we'll find out — a *negative result is still informative* and the design accommodates it.
- **Risk:** If the user's crawl source is sparse on sensitive-looking paths, the model has nothing relevant to learn. README will note this and suggest pointing the crawler at a directory with at least some realistic structure.
- **Open:** Whether to also add a UMAP plot in addition to PCA. Deferred — PCA is enough for the MVP; UMAP can be added trivially later if user wants.
