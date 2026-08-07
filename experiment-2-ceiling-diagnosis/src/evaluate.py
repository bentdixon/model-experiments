"""
The shared cross-validation loop.

One implementation, used by every stage, so that a number from stage 3 is
comparable to a number from stage 1: same folds, same metrics, same handling of
scores. Per-fold rows are returned rather than aggregates -- dispersion across
folds is what decides whether a difference is real, so it must survive to the
report.
"""
from typing import Callable, List, Tuple

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from .models import score_samples


def run_cv(factory: Callable[[], object], X: np.ndarray, y: np.ndarray, groups: np.ndarray,
           folds: List[Tuple[np.ndarray, np.ndarray]], needs_groups: bool = False,
           **tags) -> pl.DataFrame:
    """
    Per-fold AUROC/AUPRC for one estimator on one matrix.

    `needs_groups` forwards the training-fold group vector into fit, which a
    GridSearchCV needs in order to group its nested inner split. Without it the
    inner split would be ungrouped and tuning would leak across subjects.
    """
    rows = []
    for i, (tr, te) in enumerate(folds):
        est = factory()  # a fresh estimator per fold; no state crosses folds
        if needs_groups:
            est.fit(X[tr], y[tr], groups=groups[tr])
        else:
            est.fit(X[tr], y[tr])

        s = score_samples(est, X[te])
        prevalence = float(y[te].mean())
        rows.append({
            **tags,
            "fold": i,
            "auroc": float(roc_auc_score(y[te], s)),
            "auprc": float(average_precision_score(y[te], s)),
            "prevalence": prevalence,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
        })
    return pl.DataFrame(rows)


def run_cv_multiclass(factory: Callable[[], object], X: np.ndarray, y: np.ndarray,
                      groups: np.ndarray, folds, **tags) -> pl.DataFrame:
    """
    Balanced accuracy per fold for the stage-2 nuisance probes, alongside the
    majority-class baseline computed on the same test fold. Balanced accuracy
    without that baseline is uninterpretable when the nuisance is skewed.
    """
    rows = []
    for i, (tr, te) in enumerate(folds):
        # A class present only in the test fold cannot be predicted; excluding
        # those rows keeps balanced accuracy comparable to its stated baseline.
        seen = np.isin(y[te], np.unique(y[tr]))
        if seen.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        est = factory()
        est.fit(X[tr], y[tr])
        pred = est.predict(X[te][seen])
        majority = np.unique(y[tr], return_counts=True)
        baseline_pred = np.full(seen.sum(), majority[0][majority[1].argmax()])
        rows.append({
            **tags,
            "fold": i,
            "balanced_accuracy": float(balanced_accuracy_score(y[te][seen], pred)),
            "majority_baseline": float(balanced_accuracy_score(y[te][seen], baseline_pred)),
            "n_classes": int(len(np.unique(y[tr]))),
            "n_test": int(seen.sum()),
        })
    return pl.DataFrame(rows)


def summarize(df: pl.DataFrame, by: List[str], metrics=("auroc", "auprc")) -> pl.DataFrame:
    """mean +/- std across folds, with n_folds stated."""
    aggs = [pl.len().alias("n_folds")]
    for m in metrics:
        if m in df.columns:
            aggs += [pl.col(m).mean().alias(f"{m}_mean"), pl.col(m).std().alias(f"{m}_std")]
    if "prevalence" in df.columns:
        aggs.append(pl.col("prevalence").mean().alias("prevalence"))
    return df.group_by(by).agg(aggs).sort(by)


def fmt(df: pl.DataFrame, by: List[str], metrics=("auroc", "auprc")) -> pl.DataFrame:
    """Summary rendered as `mean ± std` strings for the markdown report."""
    s = summarize(df, by, metrics)
    cols = list(by) + ["n_folds"]
    out = s.select(cols)
    for m in metrics:
        if f"{m}_mean" in s.columns:
            out = out.with_columns(
                (s[f"{m}_mean"].round(3).cast(pl.String) + " ± " + s[f"{m}_std"].round(3).cast(pl.String))
                .alias(m)
            )
    if "prevalence" in s.columns:
        out = out.with_columns(s["prevalence"].round(3).alias("prevalence"))
    sort_key = f"{metrics[0]}_mean"
    return out.with_columns(s[sort_key].alias("_sort")).sort("_sort", descending=True).drop("_sort")
