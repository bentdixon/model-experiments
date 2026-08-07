"""
Stage 3: geometry interventions.

Question: is anisotropy costing performance?

The classifier is fixed to the best linear model from stage 1 and only the
preprocessing varies. Every transform is a Pipeline step, so all of them fit on
training folds only -- applying whitening or all-but-the-top to the full matrix
would leak test-set variance structure into every fold and inflate the result.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import polars as pl

from src.data import load_config, load_views
from src.evaluate import fmt, run_cv, summarize
from src.folds import load_holdout, make_folds, verify_no_subject_leak
from src.models import TUNED_MODELS, model_zoo, preprocessing_conditions
from src.report import append_section, md_table, stage_section, write_csv

LINEAR_MODELS = ["logistic_l2", "lda_shrunk"]
GAIN_THRESHOLD = 0.02   # beating `standardize` by less than this is not a gain


def geometry_stats(X: np.ndarray, y: np.ndarray, folds) -> pl.DataFrame:
    """
    Descriptive geometry, computed on TRAINING folds only and averaged, so these
    numbers describe the same data the classifiers actually saw.
    """
    rows = []
    for tr, _ in folds[:5]:   # one repeat is enough for descriptive statistics
        Xt = X[tr]
        Xc = Xt - Xt.mean(axis=0)

        # Within-class covariance: pooled across classes after removing each
        # class mean, which is the covariance the linear discriminant inverts.
        W = np.concatenate([Xt[y[tr] == c] - Xt[y[tr] == c].mean(axis=0) for c in (0, 1)])
        ev = np.linalg.eigvalsh(np.cov(W, rowvar=False))[::-1]
        nz = ev[ev > 1e-10]

        # Cosine similarity between random pairs, before and after centering.
        rng = np.random.default_rng(0)
        i, j = rng.integers(0, len(Xt), 2000), rng.integers(0, len(Xt), 2000)
        cos = lambda A, B: float(np.mean(np.sum(A * B, axis=1) /
                                         (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))))
        v = Xt.var(axis=0)
        rows.append({
            "cond_ratio_nonzero_eigs": float(nz[0] / nz[-1]) if len(nz) else float("nan"),
            "var_frac_top10": float(ev[:10].sum() / ev.sum()),
            "mean_cos_raw": cos(Xt[i], Xt[j]),
            "mean_cos_centered": cos(Xc[i], Xc[j]),
            "coords_over_10x_median_var": int((v > 10 * np.median(v)).sum()),
        })
    df = pl.DataFrame(rows)
    return pl.DataFrame({
        "statistic": df.columns,
        "mean_over_train_folds": [round(float(df[c].mean()), 4) for c in df.columns],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    Xs, meta = load_views(cfg)
    analysis_idx, _ = load_holdout()
    a_meta = meta[analysis_idx.tolist()]

    y = a_meta["label"].to_numpy()
    groups = a_meta["subject_id"].to_numpy()
    folds = make_folds(y, groups, cfg)
    verify_no_subject_leak(folds, groups)

    # Best LINEAR model and view from stage 1; the stage varies preprocessing, so
    # the classifier must be held fixed and must be one whose geometry sensitivity
    # is the thing under test.
    s1 = pl.read_csv(_bootstrap.EXP_DIR / "results" / "stage1" / "per_fold.csv")
    best = (summarize(s1.filter(pl.col("model").is_in(LINEAR_MODELS)), ["view", "model"])
            .sort("auroc_mean", descending=True).row(0, named=True))
    best_view, best_model = best["view"], best["model"]
    X = Xs[best_view][analysis_idx]
    print(f"[stage3] fixed classifier: {best_model} on {best_view}")

    # The zoo entry already carries its own scaler; strip it so the stage-3
    # condition is the only preprocessing in the pipeline.
    from sklearn.pipeline import Pipeline
    base = model_zoo(cfg)[best_model]()
    inner = base.estimator if hasattr(base, "estimator") else base
    clf_step = inner.steps[-1]
    grid = base.param_grid if hasattr(base, "param_grid") else None
    needs_groups = best_model in TUNED_MODELS

    def make_factory(steps_fn):
        def factory():
            pipe = Pipeline(steps_fn() + [clf_step])
            if grid is None:
                return pipe
            from sklearn.model_selection import GridSearchCV
            from src.folds import inner_cv
            return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv(cfg), n_jobs=-1)
        return factory

    # PCA cannot request more components than the smaller of the training-fold
    # size and the embedding dimension; such conditions are skipped and named
    # rather than silently clamped to a different k than the label claims.
    max_k = min(X.shape[1], min(len(tr) for tr, _ in folds))
    conditions = {n: f for n, f in preprocessing_conditions(cfg).items()
                  if not (n.startswith("whiten_") and int(n.split("_")[1]) > max_k)}
    skipped_k = [n for n in preprocessing_conditions(cfg) if n not in conditions]

    frames = []
    for cname, steps_fn in conditions.items():
        print(f"[stage3] {cname}")
        frames.append(run_cv(make_factory(steps_fn), X, y, groups, folds,
                             needs_groups=needs_groups, condition=cname))
    per_fold = pl.concat(frames)
    write_csv(per_fold, "stage3", "per_fold", force=args.force)

    table = fmt(per_fold, ["condition"])
    summary = summarize(per_fold, ["condition"])
    stats = geometry_stats(X, y, folds)
    write_csv(stats, "stage3", "geometry_stats", force=args.force)

    ref = float(summary.filter(pl.col("condition") == "standardize")["auroc_mean"][0])
    ref_std = float(summary.filter(pl.col("condition") == "standardize")["auroc_std"][0])
    top = summary.sort("auroc_mean", descending=True).row(0, named=True)
    gain = top["auroc_mean"] - ref

    # Is whiten_k monotonic in k? Reporting only the best k would hide a
    # non-monotonic curve, which is the signature of an unsupervised projection
    # discarding low-variance signal at some component counts and not others.
    wk = (summary.filter(pl.col("condition").str.starts_with("whiten_"))
                 .with_columns(pl.col("condition").str.replace("whiten_", "").cast(pl.Int64).alias("k"))
                 .sort("k"))
    ks, aurocs = wk["k"].to_list(), wk["auroc_mean"].to_list()
    diffs = np.diff(aurocs)
    monotonic = bool(np.all(diffs >= 0) or np.all(diffs <= 0))
    whiten_note = (
        "`whiten_k` is monotonic in k: " if monotonic else
        "**`whiten_k` is NOT monotonic in k**, so the best k is a selection artefact as much "
        "as a finding: "
    ) + ", ".join(f"k={k}: {a:.3f}" for k, a in zip(ks, aurocs))
    if skipped_k:
        whiten_note += (f"\n\nSkipped as infeasible (k exceeds min(d, n_train) = {max_k}): "
                        + ", ".join(f"`{s}`" for s in skipped_k) + ".")

    if gain <= GAIN_THRESHOLD:
        exit_condition = "no condition beats `standardize` meaningfully"
        decision = (
            f"The best condition (`{top['condition']}`, {top['auroc_mean']:.3f}) exceeds "
            f"`standardize` ({ref:.3f}) by {gain:+.3f}, inside the {GAIN_THRESHOLD} threshold "
            f"and well inside the fold standard deviation ({ref_std:.3f}). **Geometry is not "
            "the binding constraint.** This is a real finding, and it weakens the case for "
            "stage 5: if reshaping the representation does not help, learning a new one is "
            "unlikely to. `standardize` is carried forward to stage 4."
        )
        carry = "standardize"
    else:
        exit_condition = "geometry intervention gives a clear gain"
        decision = (
            f"`{top['condition']}` beats `standardize` by {gain:+.3f} AUROC "
            f"({top['auroc_mean']:.3f} vs {ref:.3f}). Geometry matters. "
            f"`{top['condition']}` is carried forward as the default preprocessing for "
            "stages 4-5."
        )
        carry = top["condition"]

    (_bootstrap.EXP_DIR / "results" / "stage3" / "carry_forward.txt").write_text(
        f"{best_view}\n{best_model}\n{carry}\n")

    body = stage_section(
        "stage3", "Stage 3: geometry interventions", "Is anisotropy costing performance?",
        [
            ("Fixed classifier",
             f"`{best_model}` on `{best_view}` -- the best linear model from stage 1. "
             "Only preprocessing varies below."),
            (f"Results ({len(folds)} folds, subject-grouped)", table),
            ("", whiten_note + "\n\nPCA selects directions by total variance and is blind to the "
                 "label, so whitening to k components can discard a low-variance clinical signal. "
                 "Read the k curve, not the best k."),
            ("Descriptive geometry (training folds only)", stats),
            ("Exit condition", f"**{exit_condition}**\n\n{decision}"),
        ],
    )
    append_section("stage3", body)

    print(md_table(table))
    print(f"\nexit condition: {exit_condition}\n{decision}")


if __name__ == "__main__":
    main()
