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
- `per_class` — precision / recall / F1 / support per label, after Hungarian
  remap of clusters→labels.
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
