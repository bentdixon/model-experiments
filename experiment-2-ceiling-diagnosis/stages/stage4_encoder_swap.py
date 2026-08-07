"""
Stage 4: encoder comparison.

Question: how much of the result is specific to the current encoder?

Additional frozen encoders under identical pooling, identical folds, the best
linear model from stage 1 and the best preprocessing from stage 3. Only the
representation changes.
"""
import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import polars as pl

from src.data import _max_length, build_or_load, effective_max_length, load_config, load_views
from src.evaluate import fmt, run_cv, summarize
from src.folds import load_holdout, make_folds, verify_no_subject_leak
from src.models import TUNED_MODELS, model_zoo, preprocessing_conditions
from src.report import append_section, md_table, stage_section, write_csv

SPREAD_THRESHOLD = 0.03   # encoders within this range count as indistinguishable


def anisotropy(X: np.ndarray) -> dict:
    v = X.var(axis=0)
    Xc = X - X.mean(axis=0)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(X), 2000), rng.integers(0, len(X), 2000)
    cos = lambda A, B: float(np.mean(np.sum(A * B, axis=1) /
                                     (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))))
    ev = np.linalg.eigvalsh(np.cov(Xc, rowvar=False))[::-1]
    return {
        "dim": int(X.shape[1]),
        "mean_cos_raw": round(cos(X[i], X[j]), 3),
        "mean_cos_centered": round(cos(Xc[i], Xc[j]), 3),
        "var_frac_top10": round(float(ev[:10].sum() / ev.sum()), 3),
        "coords_over_10x_median_var": int((v > 10 * np.median(v)).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    _, meta = load_views(cfg)
    analysis_idx, _ = load_holdout()
    a_meta = meta[analysis_idx.tolist()]
    y = a_meta["label"].to_numpy()
    groups = a_meta["subject_id"].to_numpy()
    folds = make_folds(y, groups, cfg)
    verify_no_subject_leak(folds, groups)

    best_view, best_model, carry = (
        (_bootstrap.EXP_DIR / "results" / "stage3" / "carry_forward.txt")
        .read_text().strip().split("\n")
    )
    print(f"[stage4] {best_model} + `{carry}` preprocessing, both pooling views")

    from sklearn.pipeline import Pipeline
    base = model_zoo(cfg)[best_model]()
    inner = base.estimator if hasattr(base, "estimator") else base
    clf_step = inner.steps[-1]
    grid = base.param_grid if hasattr(base, "param_grid") else None
    steps_fn = preprocessing_conditions(cfg)[carry]
    needs_groups = best_model in TUNED_MODELS

    def factory():
        pipe = Pipeline(steps_fn() + [clf_step])
        if grid is None:
            return pipe
        from sklearn.model_selection import GridSearchCV
        from src.folds import inner_cv
        return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv(cfg), n_jobs=-1)

    encoders = [{"model_id": cfg["encoder"]["model_id"], "load_mode": cfg["encoder"]["load_mode"]}]
    encoders += cfg["stage4_encoders"]

    frames, geo_rows = [], []
    for spec in encoders:
        mid, lm = spec["model_id"], spec["load_mode"]
        for view in cfg["views"]:
            t0 = time.time()
            X_full, m = build_or_load(cfg, view, model_id=mid, load_mode=lm)
            elapsed = time.time() - t0
            if not m.equals(meta):
                raise RuntimeError(f"{mid}/{view}: metadata does not match the reference cohort")
            X = X_full[analysis_idx]
            print(f"[stage4] {mid} / {view}")
            frames.append(run_cv(factory, X, y, groups, folds, needs_groups=needs_groups,
                                 encoder=mid, view=view))
            geo_rows.append({
                "encoder": mid, "view": view,
                # What the encoder could actually attend over, after clamping the
                # requested limit to its position budget. Encoders that read less
                # of each transcript are not being compared on equal footing, and
                # this column is what makes that visible.
                "effective_max_length": effective_max_length(mid, _max_length(cfg, view)),
                "embed_wall_clock_s": round(elapsed, 1), **anisotropy(X)})

    per_fold = pl.concat(frames)
    write_csv(per_fold, "stage4", "per_fold", force=args.force)
    geo = pl.DataFrame(geo_rows)
    write_csv(geo, "stage4", "encoder_geometry", force=args.force)

    table = fmt(per_fold, ["encoder", "view"])
    summary = summarize(per_fold, ["encoder", "view"])

    # The spread that answers this stage's question is BETWEEN ENCODERS, holding
    # the pooling view fixed. Ranging over (encoder, view) pairs instead would let
    # a pooling difference -- which stage 1 already measured -- masquerade as an
    # encoder difference.
    per_view = {v: summary.filter(pl.col("view") == v) for v in cfg["views"]}
    spreads = {v: float(s["auroc_mean"].max() - s["auroc_mean"].min()) for v, s in per_view.items()}
    widest_view = max(spreads, key=spreads.get)
    spread = spreads[widest_view]
    top = per_view[widest_view].sort("auroc_mean", descending=True).row(0, named=True)
    bottom = per_view[widest_view].sort("auroc_mean").row(0, named=True)
    spread_note = "Encoder spread within each pooling view: " + ", ".join(
        f"`{v}` {s:.3f}" for v, s in spreads.items())

    if spread <= SPREAD_THRESHOLD:
        exit_condition = "encoders indistinguishable"
        decision = (
            f"Within the widest-spread pooling view (`{widest_view}`) all encoders land within "
            f"{spread:.3f} AUROC of each other "
            f"(best `{top['encoder']}` {top['auroc_mean']:.3f}, worst "
            f"`{bottom['encoder']}` {bottom['auroc_mean']:.3f}), against fold "
            f"standard deviations of ~{top['auroc_std']:.3f}. **The limitation is the task or "
            "the sample size, not the representation.** Stage 5 is unlikely to help: fine-tuning "
            "changes the representation, and changing the representation wholesale -- across "
            "pretraining objectives, scales and tokenizers -- changed nothing here."
        )
    else:
        exit_condition = "encoders differ substantially"
        decision = (
            f"Within `{widest_view}`, encoders span {spread:.3f} AUROC (best `{top['encoder']}` "
            f"{top['auroc_mean']:.3f}, worst `{bottom['encoder']}` "
            f"{bottom['auroc_mean']:.3f}). Geometry and pretraining objective matter, which "
            "strengthens the case for stage 5 -- but note the cheaper alternative it also "
            f"implies: adopting `{top['encoder']}` captures the gain with no fine-tuning, no "
            "leakage surface, and no additional compute."
        )

    body = stage_section(
        "stage4", "Stage 4: encoder comparison",
        "How much of the result is specific to the current encoder?",
        [
            ("Fixed",
             f"`{best_model}` with `{carry}` preprocessing, identical folds, both pooling views."),
            (f"Results ({len(folds)} folds, subject-grouped)", table),
            ("", spread_note),
            ("Representation geometry and embedding cost", geo),
            ("", "`effective_max_length` is the requested truncation limit clamped to each "
                 "encoder's position budget. Where it differs, the encoders did not read the "
                 "same amount of each transcript, and any AUROC difference between them is "
                 "confounded with how much text they saw."),
            ("Exit condition", f"**{exit_condition}**\n\n{decision}"),
        ],
    )
    append_section("stage4", body)

    print(md_table(table))
    print(f"\nexit condition: {exit_condition}\n{decision}")


if __name__ == "__main__":
    main()
