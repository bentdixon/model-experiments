"""
Stage 0: data validation, cohort description, and the stage-5 holdout carve-out.

Runs before everything and fails loudly. Nothing downstream is trustworthy if an
assertion here would have failed, so none of them are downgraded to warnings.

Also carves the subject-level holdout. It must happen here, before stage 1 sees
any data, or every stage-5 number is contaminated by the model selection that
stages 1-4 perform.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import polars as pl

from src.data import load_config, load_views
from src.evaluate import summarize  # noqa: F401  (kept for parity of imports across stages)
from src.folds import holdout_split, make_folds, save_holdout, verify_no_subject_leak
from src.report import append_section, md_table, stage_section, write_csv


def crosstab(meta: pl.DataFrame, key: str) -> pl.DataFrame:
    """key x label counts, with the CHR fraction that makes the skew readable."""
    t = (meta.group_by(key)
             .agg([pl.len().alias("n"),
                   pl.col("label").sum().alias("CHR"),
                   (pl.len() - pl.col("label").sum()).alias("HC")])
             .with_columns((pl.col("CHR") / pl.col("n")).round(3).alias("CHR_frac"))
             .sort("n", descending=True))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    Xs, meta = load_views(cfg)

    # ---- hard assertions -------------------------------------------------
    n = len(meta)
    for view, X in Xs.items():
        assert X.shape[0] == n, f"{view}: {X.shape[0]} rows vs {n} metadata rows"
        assert np.isfinite(X).all(), f"{view}: contains NaN or Inf"

    # A subject appearing as both CHR and HC is a data error, not something to
    # average over. Fail rather than pick a winner.
    conflicts = (meta.group_by("subject_id")
                     .agg(pl.col("label").n_unique().alias("n_labels"))
                     .filter(pl.col("n_labels") > 1))
    if len(conflicts) > 0:
        raise AssertionError(
            f"{len(conflicts)} subject(s) carry more than one label: "
            f"{conflicts['subject_id'].to_list()[:10]}"
        )

    # ---- cohort description ---------------------------------------------
    per_subject = meta.group_by("subject_id").agg([
        pl.len().alias("n_transcripts"), pl.col("label").first().alias("label"),
    ])
    tpc = per_subject["n_transcripts"]
    subject_prevalence = float(per_subject["label"].mean())

    overview = pl.DataFrame({
        "quantity": [
            "n_transcripts", "n_subjects", "embedding_dim",
            "transcripts_per_subject_min", "transcripts_per_subject_median",
            "transcripts_per_subject_max", "subjects_with_multiple_transcripts",
            "CHR_transcripts", "HC_transcripts",
            "CHR_prevalence_transcript_level", "CHR_prevalence_subject_level",
        ],
        "value": [
            str(n), str(len(per_subject)),
            ", ".join(f"{v}={Xs[v].shape[1]}" for v in cfg["views"]),
            str(int(tpc.min())), str(float(tpc.median())), str(int(tpc.max())),
            str(int((tpc > 1).sum())),
            str(int(meta["label"].sum())), str(int((1 - meta["label"]).sum())),
            f"{meta['label'].mean():.3f}", f"{subject_prevalence:.3f}",
        ],
    })

    site_tab = crosstab(meta, "site")
    lang_tab = crosstab(meta, "language")
    type_tab = crosstab(meta, "interview_type")

    # ---- embedding geometry (descriptive; whole cohort, no model fit) -----
    geom_rows = []
    for view, X in Xs.items():
        norms = np.linalg.norm(X, axis=1)
        v = X.var(axis=0)
        geom_rows.append({
            "view": view,
            "dim": int(X.shape[1]),
            "norm_mean": round(float(norms.mean()), 3),
            "norm_std": round(float(norms.std()), 3),
            "coord_var_max_over_min": round(float(v.max() / max(v.min(), 1e-12)), 1),
            "coords_over_10x_median_var": int((v > 10 * np.median(v)).sum()),
        })
    geometry = pl.DataFrame(geom_rows)

    # ---- holdout + folds -------------------------------------------------
    analysis_idx, holdout_idx = holdout_split(meta, cfg)
    save_holdout(meta, analysis_idx, holdout_idx)

    a_meta, h_meta = meta[analysis_idx], meta[holdout_idx]
    holdout_tab = pl.DataFrame({
        "split": ["analysis", "holdout"],
        "n_transcripts": [len(a_meta), len(h_meta)],
        "n_subjects": [a_meta["subject_id"].n_unique(), h_meta["subject_id"].n_unique()],
        "CHR_frac": [round(float(a_meta["label"].mean()), 3), round(float(h_meta["label"].mean()), 3)],
        "n_sites": [a_meta["site"].n_unique(), h_meta["site"].n_unique()],
    })

    y = a_meta["label"].to_numpy()
    groups = a_meta["subject_id"].to_numpy()
    folds = make_folds(y, groups, cfg)
    verify_no_subject_leak(folds, groups)

    # ---- persist ---------------------------------------------------------
    write_csv(meta, "stage0", "meta", force=args.force)
    write_csv(site_tab, "stage0", "label_by_site", force=args.force)
    write_csv(lang_tab, "stage0", "label_by_language", force=args.force)
    write_csv(overview, "stage0", "overview", force=args.force)
    write_csv(geometry, "stage0", "embedding_geometry", force=args.force)

    multi = int((tpc > 1).sum())
    body = stage_section(
        "stage0", "Stage 0: data validation", "Is the cohort what the plan assumes?",
        [
            ("Cohort", overview),
            ("Label x site", site_tab),
            ("Label x language", lang_tab),
            ("Label x interview type", type_tab),
            ("Embedding geometry (whole cohort, descriptive only)", geometry),
            ("Holdout carve-out (subject level, untouched by stages 1-4)", holdout_tab),
            ("Checks", "\n".join([
                "- Embedding/metadata row counts agree across all views: PASS",
                "- No NaN or Inf in any embedding matrix: PASS",
                "- Every subject maps to exactly one label: PASS",
                f"- Subjects with more than one baseline-session transcript: **{multi}**. "
                "Subject-level grouping is therefore load-bearing, not a formality: a plain "
                "stratified split would place these subjects on both sides of the boundary.",
                f"- Fold generation: {len(folds)} folds "
                f"({cfg['cv']['n_splits']} splits x {cfg['cv']['n_repeats']} repeats), "
                "verified free of subject leakage.",
                "- `interview_type` is constant by construction (TRANSCRIPT_DIR points at the "
                "`open` subtree), so the stage-2 interview_type probe is degenerate and is "
                "reported as skipped rather than run.",
            ])),
        ],
    )
    append_section("stage0", body)

    print(md_table(overview))
    print("\nLabel x language:\n" + md_table(lang_tab))
    print("\nLabel x site:\n" + md_table(site_tab))
    print("\nHoldout:\n" + md_table(holdout_tab))


if __name__ == "__main__":
    main()
