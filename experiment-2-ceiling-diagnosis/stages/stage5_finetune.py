"""
Stage 5: supervised contrastive fine-tuning.

Gated. The gate is checked first and the stage refuses to run unless all three
conditions hold, because this is both the most expensive stage and the one most
likely to produce an inflated result through leakage.

Expected outcome, stated in advance so it can be falsified: at this sample size
with binary labels, supervised contrastive fine-tuning is likely to tie or
underperform the regularized linear baseline. The effective number of negatives
per batch is small and the encoder has far more capacity than the labels can
constrain. The most likely failure mode is that it learns speaker or site
identity, which is checked directly by re-running the stage-2 nuisance probes on
the fine-tuned embeddings.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import polars as pl

from src.data import load_config, load_views
from src.evaluate import summarize
from src.folds import load_holdout
from src.report import append_section, stage_section

LOSO_TOLERANCE = 0.05
SPREAD_THRESHOLD = 0.03
GAIN_THRESHOLD = 0.02


def check_gate(cfg: dict) -> tuple:
    """
    (passed, rows) where rows document each condition. Conditions are read from
    the recorded stage outputs rather than re-derived, so the gate reflects what
    was actually measured.
    """
    R = _bootstrap.EXP_DIR / "results"
    rows, passed = [], []

    # 1. Signal survives leave-one-site-out.
    loso_path = R / "stage2" / "leave_one_site_out.csv"
    if not loso_path.exists():
        rows.append({"condition": "1. survives leave-one-site-out",
                     "status": "UNKNOWN", "evidence": "stage 2 has not been run"})
        passed.append(False)
    else:
        loso = pl.read_csv(loso_path)
        s1 = pl.read_csv(R / "stage1" / "per_fold.csv")
        pooled = float(summarize(s1.filter(pl.col("model") != "chance"), ["view", "model"])
                       ["auroc_mean"].max())
        w = float(np.average(loso["auroc"].to_numpy(), weights=loso["n_test"].to_numpy()))
        ok = (pooled - w) <= LOSO_TOLERANCE
        rows.append({"condition": "1. survives leave-one-site-out",
                     "status": "PASS" if ok else "FAIL",
                     "evidence": f"LOSO {w:.3f} vs pooled {pooled:.3f} (drop {pooled - w:+.3f}, "
                                 f"tolerance {LOSO_TOLERANCE})"})
        passed.append(ok)

    # 2. Representation matters: a real geometry gain, or spread across encoders.
    ev, ok2 = [], False
    s3 = R / "stage3" / "per_fold.csv"
    if s3.exists():
        g = summarize(pl.read_csv(s3), ["condition"])
        ref = float(g.filter(pl.col("condition") == "standardize")["auroc_mean"][0])
        gain = float(g["auroc_mean"].max()) - ref
        ok2 |= gain > GAIN_THRESHOLD
        ev.append(f"stage-3 best gain over standardize {gain:+.3f} (threshold {GAIN_THRESHOLD})")
    s4 = R / "stage4" / "per_fold.csv"
    if s4.exists():
        e = summarize(pl.read_csv(s4), ["encoder", "view"])
        # Between-encoder spread with pooling held fixed, matching stage 4.
        spread = max(
            float(g["auroc_mean"].max() - g["auroc_mean"].min())
            for _, g in e.group_by("view")
        )
        ok2 |= spread > SPREAD_THRESHOLD
        ev.append(f"stage-4 encoder spread {spread:.3f} (threshold {SPREAD_THRESHOLD})")
    rows.append({"condition": "2. representation matters",
                 "status": "PASS" if ok2 else ("FAIL" if ev else "UNKNOWN"),
                 "evidence": "; ".join(ev) if ev else "stages 3 and 4 have not been run"})
    passed.append(ok2)

    # 3. A genuinely untouched holdout exists.
    hp = _bootstrap.EXP_DIR / "cache" / "folds" / "holdout.json"
    if hp.exists():
        h = json.loads(hp.read_text())
        ok3 = len(h["holdout_idx"]) > 0
        ev3 = (f"{len(h['holdout_subjects'])} subjects / {len(h['holdout_idx'])} transcripts "
               "carved at stage 0, before stage 1 saw any data, and excluded from every "
               "stage-1-to-4 fold")
    else:
        ok3, ev3 = False, "no holdout was carved"
    rows.append({"condition": "3. untouched holdout exists",
                 "status": "PASS" if ok3 else "FAIL", "evidence": ev3})
    passed.append(ok3)

    return all(passed), pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    passed, gate = check_gate(cfg)

    if not passed:
        failing = gate.filter(pl.col("status") != "PASS")["condition"].to_list()
        body = stage_section(
            "stage5", "Stage 5: supervised contrastive fine-tuning (NOT RUN)",
            "Would learning a new representation help?",
            [
                ("Gate", gate),
                ("Decision", (
                    "**Not run.** The gate requires all three conditions and "
                    f"{len(failing)} did not hold: {', '.join(failing)}.\n\n"
                    "Running anyway would produce a number that cannot be interpreted: "
                    "fine-tuning on a confounded signal fits the confound harder, and "
                    "fine-tuning when the representation demonstrably does not bind spends "
                    "the most expensive stage in the plan on the constraint least likely to "
                    "be binding."
                )),
            ],
        )
        append_section("stage5", body)
        print(gate)
        print("\nGATE NOT MET -- stage 5 not run. See RESULTS.md.")
        raise SystemExit(0)

    # Gate passed. Fine-tuning lives in a separate module because it is the only
    # part of this experiment that trains an encoder, and it must not be
    # importable by accident from the frozen-encoder stages. The module is
    # written only once the gate actually passes -- an untested trainer for a
    # stage the evidence rules out is worse than no trainer at all.
    try:
        from src.supcon import run_stage5
    except ModuleNotFoundError:
        print(gate)
        raise SystemExit(
            "Gate PASSED but src/supcon.py has not been written yet. The stage-5 trainer is "
            "authored once the gate passes, against the specific evidence that opened it."
        )
    Xs, meta = load_views(cfg)
    analysis_idx, holdout_idx = load_holdout()
    body = run_stage5(cfg, meta, analysis_idx, holdout_idx, gate, force=args.force)
    append_section("stage5", body)


if __name__ == "__main__":
    main()
