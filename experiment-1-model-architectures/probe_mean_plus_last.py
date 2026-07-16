"""
Ad-hoc probe: does concatenating mean-pool and last-token features beat either
pooling alone on the CHR-vs-HC linear probe?

Motivation. mean_pool outranks last_token on every frozen raw Gemma-4 backbone
(see the pooling grid). That is an *aggregate AUROC* story; it does not say
whether the two poolings make the SAME mistakes. If their per-patient errors are
decorrelated, a head that sees both vectors could beat either alone even though
last_token is individually weaker. This script tests exactly that.

Read-only. It reuses the two dense caches the grid already built:
  mean  -> embeddings_cache/<model>__transcript__len<L>/embeddings.pt
  last  -> embeddings_cache/<model>__transcript_lasttoken__len<L>/embeddings.pt
Both were extracted from the same deterministic transcript enumeration, so row i
is the same patient in both (asserted via matching y). No extraction, no GPU
needed; nothing is written into embeddings_cache/.

For each (model, seed) it runs the identical shared pipeline (stratified split,
class-weighted BCE, youden threshold on TRAIN) on four feature sets:
  mean            (d,)      -- reproduces the grid's mean_pool
  last            (d,)      -- reproduces the grid's last_token
  concat          (2d,)     -- [mean | last], raw
  concat_z        (2d,)     -- [mean | last], each block z-scored on TRAIN stats
and records test AUROC plus, for the two standalone probes, the correlation of
their P(CHR) predictions and of their residuals (prob - y) on the test set --
the direct read on complementarity.

Usage (on the cluster, where the caches live):
  .venv/bin/python probe_mean_plus_last.py \
      --models google/gemma-4-E2B google/gemma-4-E4B google/gemma-4-31B \
      --max-length 8192 --seeds 42 43 44
Writes results/mean_plus_last.csv (gitignored) and prints a summary table.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import csv
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from shared.utils import (
    set_seed,
    embedding_cache_dir,
    stratified_split,
    take,
    train_head,
    predict_probs,
    select_threshold,
    compute_metrics,
    _REPO_ROOT,
)

EPOCHS = 100        # match the grid
LR = 1e-3
ACCUM_STEPS = 8
TEST_SIZE = 0.20
CRITERION = "youden"


class LinearHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.fc(x)


def load_cache_direct(model_id: str, kind: str, max_length: int):
    """Load X, y straight from a dense cache dir, bypassing config/fingerprint
    checks (read-only analysis; the dir name already keys model/kind/length)."""
    cache_dir = embedding_cache_dir(model_id, kind, max_length)
    data = os.path.join(cache_dir, "embeddings.pt")
    if not os.path.exists(data):
        raise FileNotFoundError(f"no cache at {data} (run the grid first?)")
    rec = torch.load(data)
    return rec["X"].float(), rec["y"].numpy().astype(np.float32)


def train_auroc(X, y, train_idx, test_idx, seed, device):
    """Train one linear head on feature tensor X, return (test AUROC, test probs)."""
    set_seed(seed)  # reseed so head init + shuffling match across feature sets
    X_train, X_test = take(X, train_idx), take(X, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    head = LinearHead(X.shape[1])
    train_head(head, X_train, y_train, X_test, y_test, device,
               epochs=EPOCHS, lr=LR, accum_steps=ACCUM_STEPS)
    # threshold tuned on TRAIN only (kept for parity; AUROC is threshold-free)
    train_probs = predict_probs(head, X_train, device)
    select_threshold(train_probs, y_train, CRITERION)
    test_probs = predict_probs(head, X_test, device)
    m = compute_metrics(test_probs, y_test, 0.5)
    return m["auroc"], test_probs


def zscore_blocks(mean_X, last_X, train_idx):
    """Z-score mean and last blocks separately on TRAIN stats, then concat."""
    def z(A):
        mu = A[train_idx].mean(0, keepdim=True)
        sd = A[train_idx].std(0, keepdim=True).clamp(min=1e-6)
        return (A - mu) / sd
    return torch.cat([z(mean_X), z(last_X)], dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--gpu", type=int, default=None,
                   help="CUDA device index; omit to run the (tiny) heads on CPU")
    args = p.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    print(f"device={device}")

    rows = []  # per (model, seed)
    for model_id in args.models:
        mean_X, y_mean = load_cache_direct(model_id, "transcript", args.max_length)
        last_X, y_last = load_cache_direct(model_id, "transcript_lasttoken", args.max_length)
        assert np.array_equal(y_mean, y_last), (
            f"{model_id}: mean/last caches are not row-aligned (y differs)")
        assert mean_X.shape[0] == last_X.shape[0]
        y = y_mean
        concat_X = torch.cat([mean_X, last_X], dim=1)
        print(f"\n### {model_id}: N={mean_X.shape[0]} d={mean_X.shape[1]} "
              f"(concat 2d={concat_X.shape[1]})")

        for seed in args.seeds:
            train_idx, test_idx = stratified_split(y, TEST_SIZE, seed)
            y_test = y[test_idx]

            a_mean, p_mean = train_auroc(mean_X, y, train_idx, test_idx, seed, device)
            a_last, p_last = train_auroc(last_X, y, train_idx, test_idx, seed, device)
            a_cat, _ = train_auroc(concat_X, y, train_idx, test_idx, seed, device)
            concat_z = zscore_blocks(mean_X, last_X, train_idx)
            a_catz, _ = train_auroc(concat_z, y, train_idx, test_idx, seed, device)

            # complementarity of the two standalone probes on the test set
            pred_corr = float(np.corrcoef(p_mean, p_last)[0, 1])
            res_corr = float(np.corrcoef(p_mean - y_test, p_last - y_test)[0, 1])

            rows.append({
                "model": model_id, "seed": seed,
                "auroc_mean": a_mean, "auroc_last": a_last,
                "auroc_concat": a_cat, "auroc_concat_z": a_catz,
                "pred_corr": pred_corr, "res_corr": res_corr,
            })
            print(f"  seed {seed}: mean={a_mean:.4f} last={a_last:.4f} "
                  f"concat={a_cat:.4f} concat_z={a_catz:.4f} "
                  f"| pred_corr={pred_corr:.3f} res_corr={res_corr:.3f}")

    # aggregate mean +/- sd over seeds
    def agg(vals):
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
        return m, sd

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    print("\n" + "=" * 88)
    print(f"{'model':<26} {'mean':>13} {'last':>13} {'concat':>13} "
          f"{'concat_z':>13} {'predρ':>7} {'resρ':>7}")
    print("-" * 88)
    for model_id, rs in by_model.items():
        cells = []
        for k in ("auroc_mean", "auroc_last", "auroc_concat", "auroc_concat_z"):
            m, sd = agg([r[k] for r in rs])
            cells.append(f"{m:.3f}±{sd:.3f}")
        pc, _ = agg([r["pred_corr"] for r in rs])
        rc, _ = agg([r["res_corr"] for r in rs])
        short = model_id.split("/")[-1]
        print(f"{short:<26} {cells[0]:>13} {cells[1]:>13} {cells[2]:>13} "
              f"{cells[3]:>13} {pc:>7.3f} {rc:>7.3f}")
    print("=" * 88)
    print("predρ/resρ: correlation of the mean- and last-probe test predictions / "
          "residuals\n(low ρ => complementary; concat can then beat either).")

    out = os.path.join(_REPO_ROOT, "results", "mean_plus_last.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
