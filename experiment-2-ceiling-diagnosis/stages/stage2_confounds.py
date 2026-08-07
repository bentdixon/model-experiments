"""
Stage 2: confound audit.

Question: is the signal clinical, or is it site, language, or transcript length?

This is the stage most likely to change the direction of the project, so it runs
before any geometry work. Its exit condition can terminate the whole plan.

The risk being measured is a product, not a sum: a nuisance variable that is
highly decodable from the embeddings AND strongly associated with the label is a
confound the classifier will exploit. Either alone is unremarkable.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import polars as pl
from scipy.stats import chi2_contingency, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_config, load_views
from src.evaluate import fmt, run_cv, run_cv_multiclass, summarize
from src.folds import load_holdout, make_folds, verify_no_subject_leak
from src.models import TUNED_MODELS, model_zoo
from src.report import append_section, md_table, stage_section, write_csv

LOSO_TOLERANCE = 0.05   # pooled-minus-LOSO drop beyond this counts as a collapse
MIN_LANG_N = 60         # minimum transcripts for a within-language run
MIN_LANG_PER_CLASS = 15


def probe_pipeline():
    """
    Fixed-C multinomial logistic probe. The nuisance question is "how much of this
    variable is linearly present in the embedding", not "what is the best
    achievable decoding", so tuning C would add 4x the compute without changing
    the reading.
    """
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, C=1.0))])


def cramers_v(a: np.ndarray, b: np.ndarray) -> tuple:
    """Cramér's V and the chi-square p-value for two categorical vectors."""
    ct = pl.DataFrame({"a": a, "b": b}).pivot(on="b", index="a", aggregate_function="len",
                                              values="b").fill_null(0)
    table = ct.drop("a").to_numpy()
    chi2, p, _, _ = chi2_contingency(table)
    n = table.sum()
    r, k = table.shape
    denom = n * (min(r, k) - 1)
    return (float(np.sqrt(chi2 / denom)) if denom > 0 else float("nan")), float(p)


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

    # The best stage-1 model, carried forward rather than re-chosen here.
    s1 = pl.read_csv(_bootstrap.EXP_DIR / "results" / "stage1" / "per_fold.csv")
    best = (summarize(s1.filter(pl.col("model") != "chance"), ["view", "model"])
            .sort("auroc_mean", descending=True).row(0, named=True))
    best_view, best_model = best["view"], best["model"]
    X = Xs[best_view][analysis_idx]
    print(f"[stage2] carrying forward stage-1 best: {best_model} on {best_view} "
          f"(AUROC {best['auroc_mean']:.3f})")

    # ---- 2a. nuisance decodability --------------------------------------
    tokens = a_meta["n_tokens"].to_numpy()
    tercile = np.digitize(tokens, np.quantile(tokens, [1 / 3, 2 / 3]))
    targets = {
        "site": a_meta["site"].to_numpy(),
        "language": a_meta["language"].to_numpy(),
        "n_tokens_tercile": tercile.astype(str),
    }
    probe_frames = []
    for tname, tvals in targets.items():
        print(f"[stage2a] decoding {tname}")
        probe_frames.append(run_cv_multiclass(probe_pipeline, X, tvals, groups, folds,
                                              target=tname))
    probes = pl.concat(probe_frames)
    decodability = fmt(probes, ["target"], metrics=("balanced_accuracy", "majority_baseline"))

    # n_tokens as a continuous regression target, on the same folds.
    r2s = []
    for tr, te in folds:
        reg = Pipeline([("scale", StandardScaler()), ("clf", Ridge(alpha=1.0))])
        reg.fit(X[tr], tokens[tr])
        r2s.append(r2_score(tokens[te], reg.predict(X[te])))
    tokens_r2 = float(np.mean(r2s)), float(np.std(r2s))

    # ---- 2b. imbalance quantification (subject level) --------------------
    subj = a_meta.group_by("subject_id").agg([
        pl.col("label").first(), pl.col("site").first(), pl.col("language").first(),
        pl.col("n_tokens").median().alias("n_tokens"),
    ])
    s_label = subj["label"].to_numpy().astype(str)
    s_tokens = subj["n_tokens"].to_numpy()
    v_rows = []
    for name, vals in [("site", subj["site"].to_numpy()),
                       ("language", subj["language"].to_numpy()),
                       ("n_tokens_tercile",
                        np.digitize(s_tokens, np.quantile(s_tokens, [1 / 3, 2 / 3])).astype(str))]:
        v, p = cramers_v(vals, s_label)
        v_rows.append({"nuisance": name, "cramers_v": round(v, 3),
                       "chi2_p": float(f"{p:.3g}"), "n_levels": int(len(np.unique(vals)))})
    imbalance = pl.DataFrame(v_rows)

    # ---- 2c. length -------------------------------------------------------
    norm_rho_rows = []
    for view in cfg["views"]:
        norms = np.linalg.norm(Xs[view][analysis_idx], axis=1)
        rho, p = spearmanr(norms, tokens)
        norm_rho_rows.append({"view": view, "spearman_norm_vs_n_tokens": round(float(rho), 3),
                              "p": float(f"{p:.3g}")})
    length_corr = pl.DataFrame(norm_rho_rows)

    # n_tokens alone as a classifier, on the same folds.
    len_only = run_cv(lambda: Pipeline([("scale", StandardScaler()),
                                        ("clf", LogisticRegression(max_iter=5000))]),
                      tokens.reshape(-1, 1), y, groups, folds, view="n_tokens_only",
                      model="logistic_l2")
    len_only_auroc = float(len_only["auroc"].mean()), float(len_only["auroc"].std())
    length_gap = best["auroc_mean"] - len_only_auroc[0]

    # ---- 2d. confound-controlled re-evaluation ---------------------------
    zoo = model_zoo(cfg)
    factory, needs_groups = zoo[best_model], best_model in TUNED_MODELS

    # Leave-one-site-out. A site is testable only if its held-out rows contain
    # both classes; AUROC is undefined otherwise.
    sites = a_meta["site"].to_numpy()
    loso_rows, loso_skipped = [], []
    for site in sorted(set(sites)):
        te = np.flatnonzero(sites == site)
        tr = np.flatnonzero(sites != site)
        if len(np.unique(y[te])) < 2:
            loso_skipped.append(f"{site} (n={len(te)}, single class)")
            continue
        est = factory()
        if needs_groups:
            est.fit(X[tr], y[tr], groups=groups[tr])
        else:
            est.fit(X[tr], y[tr])
        from src.models import score_samples
        s = score_samples(est, X[te])
        loso_rows.append({"site": site, "n_test": len(te),
                          "CHR_frac": round(float(y[te].mean()), 3),
                          "auroc": round(float(roc_auc_score(y[te], s)), 3)})
    loso = pl.DataFrame(loso_rows).sort("n_test", descending=True)
    # Weighted by test size: the unweighted mean would let a 12-transcript site
    # count as much as a 1200-transcript one.
    loso_weighted = float(np.average(loso["auroc"].to_numpy(), weights=loso["n_test"].to_numpy()))
    loso_drop = best["auroc_mean"] - loso_weighted

    # Within-language, where sample size permits.
    lang = a_meta["language"].to_numpy()
    wl_rows, wl_skipped = [], []
    for L in sorted(set(lang)):
        sel = np.flatnonzero(lang == L)
        yl, gl = y[sel], groups[sel]
        if len(sel) < MIN_LANG_N or min(int(yl.sum()), int((1 - yl).sum())) < MIN_LANG_PER_CLASS:
            wl_skipped.append(f"{L} (n={len(sel)}, CHR={int(yl.sum())}, HC={int((1 - yl).sum())})")
            continue
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["cv"]["seed"])
        lf = list(sgkf.split(np.zeros(len(sel)), yl, gl))
        df = run_cv(factory, X[sel], yl, gl, lf, needs_groups=needs_groups, language=L)
        wl_rows.append({"language": L, "n": len(sel), "CHR_frac": round(float(yl.mean()), 3),
                        "auroc": f"{df['auroc'].mean():.3f} ± {df['auroc'].std():.3f}",
                        "auroc_mean": float(df["auroc"].mean())})
    within_lang = pl.DataFrame(wl_rows).drop("auroc_mean") if wl_rows else pl.DataFrame()

    # ---- exit condition --------------------------------------------------
    max_v = float(imbalance["cramers_v"].max())
    site_summary = summarize(probes.filter(pl.col("target") == "site"), ["target"],
                             metrics=("balanced_accuracy", "majority_baseline"))
    site_decode = float(site_summary["balanced_accuracy_mean"][0])
    site_baseline = float(site_summary["majority_baseline_mean"][0])
    # Normalized lift: the share of the headroom above the baseline that the probe
    # actually recovers. A raw difference is not comparable across targets, since
    # site has 34 levels (baseline ~0.03) and the terciles have 3 (baseline 0.33).
    site_lift = (site_decode - site_baseline) / max(1 - site_baseline, 1e-9)
    highly_decodable = site_lift > 0.20
    collapses = loso_drop > LOSO_TOLERANCE

    if highly_decodable and max_v > 0.3 and collapses:
        exit_condition = "substantially confounded"
        decision = (
            f"**STOP THE PLAN HERE.** Site is highly decodable from the embeddings "
            f"(balanced accuracy {site_decode:.3f} vs {site_baseline:.3f} baseline, "
            f"{site_lift:.0%} of the available headroom), the "
            f"strongest nuisance-label association is Cramér's V = {max_v:.3f}, and "
            f"leave-one-site-out performance falls {loso_drop:.3f} AUROC below pooled "
            f"({loso_weighted:.3f} vs {best['auroc_mean']:.3f}). All three conditions hold, so "
            "the pooled result is substantially confounded. Stages 3-5 on this data would "
            "produce results that do not replicate. The correct next step is design-level, not "
            "modeling-level: matched sampling, site-stratified analysis, or explicit adjustment."
        )
        proceed = False
    elif collapses:
        exit_condition = "leave-one-site-out degrades but not all confound conditions hold"
        decision = (
            f"Leave-one-site-out falls {loso_drop:.3f} below pooled ({loso_weighted:.3f} vs "
            f"{best['auroc_mean']:.3f}), beyond the {LOSO_TOLERANCE} tolerance, but the full "
            f"confound conjunction does not hold (site decodability recovers "
            f"{site_lift:.0%} of the headroom above baseline, max Cramér's V {max_v:.3f}). "
            "The signal is "
            "partly site-specific. Proceeding to stage 3 with that caveat attached to every "
            "downstream number."
        )
        proceed = True
    else:
        exit_condition = "leave-one-site-out holds up"
        decision = (
            f"Leave-one-site-out is within {abs(loso_drop):.3f} of pooled "
            f"({loso_weighted:.3f} vs {best['auroc_mean']:.3f}), inside the "
            f"{LOSO_TOLERANCE} tolerance. The signal is not purely site-driven. "
            "Proceeding to stage 3."
        )
        proceed = True

    write_csv(probes, "stage2", "nuisance_probes_per_fold", force=args.force)
    write_csv(imbalance, "stage2", "cramers_v", force=args.force)
    write_csv(loso, "stage2", "leave_one_site_out", force=args.force)
    write_csv(len_only, "stage2", "length_only_per_fold", force=args.force)
    if len(within_lang):
        write_csv(within_lang, "stage2", "within_language", force=args.force)

    length_verdict = (
        f"**Headline finding: `n_tokens` alone reaches AUROC {len_only_auroc[0]:.3f} ± "
        f"{len_only_auroc[1]:.3f}, within {length_gap:.3f} of the best embedding model "
        f"({best['auroc_mean']:.3f}). The embedding pipeline is behaving substantially as an "
        "expensive length detector.**"
        if length_gap < 0.05 else
        f"`n_tokens` alone reaches AUROC {len_only_auroc[0]:.3f} ± {len_only_auroc[1]:.3f}, "
        f"{length_gap:.3f} below the best embedding model ({best['auroc_mean']:.3f}). Length is "
        "not sufficient to explain the result."
    )

    body = stage_section(
        "stage2", "Stage 2: confound audit",
        "Is the signal clinical, or is it site, language, or transcript length?",
        [
            ("Carried forward from stage 1",
             f"`{best_model}` on `{best_view}` (pooled AUROC "
             f"{best['auroc_mean']:.3f} ± {best['auroc_std']:.3f})."),
            ("2a. Nuisance decodability (balanced accuracy, same folds)", decodability),
            ("", f"`n_tokens` as continuous regression: R² = {tokens_r2[0]:.3f} ± "
                 f"{tokens_r2[1]:.3f}.\n\n"
                 "`interview_type` is constant in this cohort and was not probed."),
            ("2b. Imbalance vs label (Cramér's V, subject level)", imbalance),
            ("2c. Length", length_corr),
            ("", length_verdict),
            ("2d. Leave-one-site-out", loso),
            ("", f"Test-size-weighted mean AUROC across held-out sites: **{loso_weighted:.3f}** "
                 f"(pooled {best['auroc_mean']:.3f}, drop {loso_drop:+.3f}).\n\n"
                 + ("Skipped sites (single class in the held-out rows, AUROC undefined): "
                    + ", ".join(loso_skipped) if loso_skipped else "No sites skipped.")),
            ("2d. Within-language",
             within_lang if len(within_lang) else "No language met the sample-size floor."),
            ("", "Languages skipped for insufficient sample: " + ", ".join(wl_skipped)
                 if wl_skipped else ""),
            ("Exit condition", f"**{exit_condition}**\n\n{decision}"),
        ],
    )
    append_section("stage2", body)

    print(md_table(decodability))
    print(md_table(imbalance))
    print(md_table(loso))
    print(f"\nexit condition: {exit_condition}\n{decision}")
    if not proceed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
