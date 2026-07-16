"""
Aggregate every per-model summary.csv into one cross-run comparison.

Walks results/<model>/summary.csv (written incrementally by save_results),
groups rows by (model, methodology, max_length), and reduces the seed
replicates to mean +/- sd for the headline metrics. Writes
results/comparison.csv and, if matplotlib is available, a grid of AUROC-vs-
max_length line plots (one panel per methodology, one line per model, error
bars over seeds) to results/comparison_auroc.png.

This is the read side of the hyperparameter study: run the sweep across
lengths/models/seeds, then run this once to see the length and model-size
effects side by side.

Usage:
  python compare_results.py
"""
import os
import csv
import glob
import argparse
from collections import defaultdict

# Anchor results/ to the true repo root (where pyproject.toml lives) via the
# same finder shared/utils.py uses, so this keeps working when the scripts are
# nested under experiment-1/ -- results stay at the repo root, not beside this
# file.
from shared.utils import _REPO_ROOT


def results_root(language=None):
    """Full-cohort results live under results/; a language filter (e.g. 'en')
    gets its own tree results_<code>/, matching shared.utils._results_root."""
    return os.path.join(_REPO_ROOT, "results" if not language else f"results_{language}")

# metrics averaged across seeds (mean + sd reported for each)
AGG_METRICS = [
    "auroc", "auprc_chr", "auprc_hc",
    "accuracy_tuned", "chr_f1_tuned", "chr_recall_tuned",
    "hc_f1_tuned", "hc_recall_tuned",
]

# canonical methodology order (kept in sync with shared.utils.METHOD_ORDER)
METHOD_ORDER = [
    "mean_pool", "mean_pool_ffn", "last_token", "last_token_dropout", "last_k",
    "attention_pool", "attention_pool_multihead",
    "attention_pool_ffn", "attention_pool_multihead_ffn",
]


def _mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, var ** 0.5


def load_rows(results):
    """(model, methodology, max_length) -> list of per-seed metric dicts."""
    groups = defaultdict(list)
    for path in glob.glob(os.path.join(results, "*", "summary.csv")):
        model = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (model, r["methodology"], r.get("max_length", ""))
                groups[key].append(r)
    return groups


def _method_rank(name):
    try:
        return (0, METHOD_ORDER.index(name))
    except ValueError:
        return (1, name)


def build_comparison(groups):
    def sort_key(item):
        (model, method, max_length), _ = item
        ml = int(max_length) if str(max_length).isdigit() else -1
        return (model, _method_rank(method), ml)

    fields = ["model", "methodology", "max_length", "n_seeds", "seeds"]
    for m in AGG_METRICS:
        fields += [f"{m}_mean", f"{m}_sd"]

    rows = []
    for (model, method, max_length), reps in sorted(groups.items(), key=sort_key):
        seeds = sorted(r.get("seed", "") for r in reps)
        row = {
            "model": model, "methodology": method, "max_length": max_length,
            "n_seeds": len(reps), "seeds": "|".join(seeds),
        }
        for m in AGG_METRICS:
            vals = [float(r[m]) for r in reps if r.get(m) not in (None, "")]
            if vals:
                mean, sd = _mean_sd(vals)
                row[f"{m}_mean"] = f"{mean:.4f}"
                row[f"{m}_sd"] = f"{sd:.4f}"
            else:
                row[f"{m}_mean"] = row[f"{m}_sd"] = ""
        rows.append(row)
    return fields, rows


def write_csv(fields, rows, results):
    out = os.path.join(results, "comparison.csv")
    os.makedirs(results, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}  ({len(rows)} rows)")
    return out


def plot(rows, results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return

    methods = sorted({r["methodology"] for r in rows}, key=_method_rank)
    models = sorted({r["model"] for r in rows})
    ncol = min(3, len(methods)) or 1
    nrow = (len(methods) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow), squeeze=False)

    for i, method in enumerate(methods):
        ax = axes[i // ncol][i % ncol]
        for model in models:
            pts = sorted(
                ((int(r["max_length"]), float(r["auroc_mean"]), float(r["auroc_sd"]))
                 for r in rows
                 if r["methodology"] == method and r["model"] == model
                 and str(r["max_length"]).isdigit() and r["auroc_mean"]),
                key=lambda t: t[0],
            )
            if not pts:
                continue
            xs, ys, es = zip(*pts)
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=model)
        ax.set_title(method)
        ax.set_xlabel("max_length")
        ax.set_ylabel("AUROC (mean +/- sd)")
        ax.set_xscale("log", base=2)
        ax.axhline(0.5, color="grey", ls="dashed", lw=1)
        ax.legend(fontsize=7)
    for j in range(len(methods), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    fig.tight_layout()
    out = os.path.join(results, "comparison_auroc.png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", default=None,
                   help="aggregate the language-filtered results tree "
                        "(results_<code>/) instead of the full-cohort results/")
    args = p.parse_args()
    results = results_root(args.language)

    groups = load_rows(results)
    if not groups:
        print(f"no summary.csv files found under {results}/")
        return
    fields, rows = build_comparison(groups)
    write_csv(fields, rows, results)
    plot(rows, results)


if __name__ == "__main__":
    main()
