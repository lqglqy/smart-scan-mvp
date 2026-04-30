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


# ----- Main pipeline -----------------------------------------------------------


def _device() -> "torch.device":
    import torch
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    print("[warn] MPS unavailable, falling back to CPU.", flush=True)
    return torch.device("cpu")


def _embed_texts(
    texts: list[str],
    tokenizer,
    model,
    device,
    batch_size: int,
    max_seq_len: int,
) -> np.ndarray:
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
            # Use the encoder (model.base_model) directly to get hidden states.
            hidden = model.base_model(**enc).last_hidden_state  # (B, T, D)
            mask = enc["attention_mask"]
            pooled = mean_pool(
                hidden.detach().to("cpu").numpy(),
                mask.detach().to("cpu").numpy(),
            )
            out.append(pooled)
    return np.concatenate(out, axis=0)


def _evaluate(embeddings: np.ndarray, labels: list[str]) -> dict:
    """K-Means(k=4) + Hungarian remap → ARI/NMI/silhouette + per-class P/R + centroid cosine matrix."""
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
        l: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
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
        ax.scatter(pts[m, 0], pts[m, 1], s=10, alpha=0.7, label=l, c=colors.get(l, None))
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
    _scatter_2d(
        emb_before, golden_labels,
        args.output_dir / "scatter_before.png",
        "BEFORE: distilroberta-base (off-the-shelf)",
    )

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
    _scatter_2d(
        emb_after, golden_labels,
        args.output_dir / "scatter_after.png",
        "AFTER: distilroberta-base + MLM on metadata",
    )

    # 5. Side-by-side report.
    results = {
        "before": metrics_before,
        "after": metrics_after,
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
    }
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


if __name__ == "__main__":
    main()
