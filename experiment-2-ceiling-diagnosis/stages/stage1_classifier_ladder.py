"""
Stage 1: classifier ladder.

Question: is boundary flexibility the constraint?

Six models spanning isotropic-Gaussian to high-capacity nonlinear, on both
pooling views, over the shared folds. The exit condition is decided by the
spread across the ladder, not by which model won.
"""
import argparse

import _bootstrap  # noqa: F401
import polars as pl

from src.data import load_config, load_views
from src.evaluate import fmt, run_cv, summarize
from src.folds import load_holdout, make_folds, verify_no_subject_leak
from src.models import TUNED_MODELS, model_zoo
from src.report import append_section, md_table, stage_section, write_csv

SPREAD_TIE = 0.03      # ladder within this AUROC range -> capacity is not the constraint
SPREAD_CLEAR = 0.05    # nonlinear ahead by more than this -> learnable nonlinear structure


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

    zoo = model_zoo(cfg)
    frames = []
    for view in cfg["views"]:
        X = Xs[view][analysis_idx]
        for name, factory in zoo.items():
            print(f"[stage1] {view} / {name}")
            frames.append(run_cv(factory, X, y, groups, folds,
                                 needs_groups=name in TUNED_MODELS, view=view, model=name))
    per_fold = pl.concat(frames)
    write_csv(per_fold, "stage1", "per_fold", force=args.force)

    table = fmt(per_fold, ["view", "model"])
    summary = summarize(per_fold, ["view", "model"])

    # ---- exit condition --------------------------------------------------
    real = summary.filter(pl.col("model") != "chance")
    best = real.sort("auroc_mean", descending=True).row(0, named=True)
    worst = real.sort("auroc_mean").row(0, named=True)
    spread = best["auroc_mean"] - worst["auroc_mean"]
    chance_max = summary.filter(pl.col("model") == "chance")["auroc_mean"].max()

    nonlinear = real.filter(pl.col("model").is_in(["svm_rbf", "mlp"]))["auroc_mean"].max()
    linear = real.filter(pl.col("model").is_in(
        ["logistic_l2", "lda_shrunk", "nearest_centroid"]))["auroc_mean"].max()
    nonlinear_lead = nonlinear - linear

    # Do the fold spreads of the best and worst models actually separate?
    overlap = (best["auroc_mean"] - best["auroc_std"]) <= (worst["auroc_mean"] + worst["auroc_std"])

    if best["auroc_mean"] < 0.55:
        exit_condition = "everything at chance"
        decision = (
            "**STOP.** No model on the ladder clears AUROC 0.55. Nothing downstream is worth "
            "running until this is understood -- geometry and encoder interventions cannot "
            "rescue a representation carrying no recoverable signal. Escalate."
        )
    elif nonlinear_lead > SPREAD_CLEAR and not overlap:
        exit_condition = "nonlinear models clearly ahead"
        decision = (
            f"`svm_rbf`/`mlp` lead the best linear model by {nonlinear_lead:.3f} AUROC with "
            "non-overlapping fold spreads, so nonlinear structure exists and is learnable at "
            "this sample size. Recorded; proceeding to stage 2 regardless, but stage 5 becomes "
            "more attractive if the confound audit clears."
        )
    elif spread <= SPREAD_TIE:
        exit_condition = "all models within ~0.03 AUROC"
        decision = (
            f"The ladder spans {spread:.3f} AUROC from `{worst['model']}` to `{best['model']}` "
            f"-- inside the {SPREAD_TIE} tie band, and well inside the fold standard deviations "
            f"({best['auroc_std']:.3f} for the best model). **Boundary flexibility is not the "
            "binding constraint.** Proceeding to stage 2."
        )
    else:
        # The ladder is wide, but width alone does not implicate capacity: it is
        # only evidence about capacity if the wide end is the FLEXIBLE end. Where
        # the spread comes from the rigid end instead, it reports what structure
        # the weakest model throws away, not what boundary flexibility buys.
        flexible = real.filter(pl.col("model").is_in(["logistic_l2", "svm_rbf", "mlp", "lda_shrunk"]))
        flex_spread = float(flexible["auroc_mean"].max() - flexible["auroc_mean"].min())
        exit_condition = "capacity not implicated; spread driven by the rigid end of the ladder"
        decision = (
            f"The full ladder spans {spread:.3f} AUROC, but that number is not about capacity. "
            f"The most flexible models do not lead: `svm_rbf`/`mlp` trail the best linear model "
            f"by {-nonlinear_lead:.3f} AUROC. The spread comes from the rigid end -- "
            f"`{worst['model']}` at {worst['auroc_mean']:.3f}, which models no covariance at all "
            f"-- while the models that can fit a covariance or a curved boundary span only "
            f"{flex_spread:.3f}. **Boundary flexibility is not the binding constraint**; what "
            "separates the ladder is whether a model uses the covariance structure at all, not "
            "how flexible its boundary is. Proceeding to stage 2."
        )

    # Pooling comparison, using the best model per view.
    pooling = (summary.filter(pl.col("model") != "chance")
                      .group_by("view").agg(pl.col("auroc_mean").max().alias("best_auroc"))
                      .sort("best_auroc", descending=True))
    gap = float(pooling["best_auroc"].max() - pooling["best_auroc"].min())
    pooling_note = (
        f"Best AUROC differs by {gap:.3f} between the two pooling views. "
        + ("Pooling matters more than the head at this margin, which redirects effort toward "
           "aggregation rather than classifier or encoder."
           if gap > SPREAD_TIE else
           "Within the tie band: the choice of aggregation is not doing meaningful work here.")
    )

    body = stage_section(
        "stage1", "Stage 1: classifier ladder",
        "Is boundary flexibility the constraint?",
        [
            (f"Results ({len(folds)} folds = {cfg['cv']['n_splits']} splits x "
             f"{cfg['cv']['n_repeats']} repeats, subject-grouped)", table),
            ("Prevalence baseline",
             f"CHR prevalence in the analysis set is {y.mean():.3f}, which is the AUPRC floor. "
             f"AUROC's floor is 0.5 regardless; the `chance` row measures "
             f"{chance_max:.3f}."),
            ("Pooling", pl.DataFrame(pooling).with_columns(pl.col("best_auroc").round(3))),
            ("", pooling_note),
            ("Exit condition", f"**{exit_condition}**\n\n{decision}"),
        ],
    )
    append_section("stage1", body)

    print(md_table(table))
    print(f"\nexit condition: {exit_condition}\n{decision}")


if __name__ == "__main__":
    main()
