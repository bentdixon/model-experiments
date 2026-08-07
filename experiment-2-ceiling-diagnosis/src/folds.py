"""
Holdout carve-out and the shared cross-validation folds.

Two invariants live here and nowhere else:

  * Subject-level splitting. Every split groups by subject_id, so no subject's
    transcripts span train and test. 30 subjects in this cohort have more than
    one baseline-session transcript, so this is not a formality.
  * Fixed folds across all models and all stages. Folds are generated once,
    cached to disk keyed by their config, and reloaded by every stage.
"""
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

EXP_DIR = Path(__file__).resolve().parents[1]
FOLD_CACHE = EXP_DIR / "cache" / "folds"


def holdout_split(meta: pl.DataFrame, cfg: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    (analysis_idx, holdout_idx) as row indices into meta, split at the SUBJECT
    level and stratified on the configured keys.

    Stratifying on label x site keeps the holdout's confound structure comparable
    to the analysis set; a holdout that happened to draw one site would not be a
    fair stage-5 test regardless of how the fine-tuning went.
    """
    hc = cfg["holdout"]
    keys = hc["stratify"]

    # One row per subject. A subject whose transcripts disagree on a stratifying
    # key is assigned its first value; label disagreement is a data error and is
    # caught by stage 0 before this runs.
    subj = meta.group_by("subject_id").agg([pl.col(k).first() for k in keys])
    stratum = subj.select(pl.concat_str([pl.col(k).cast(pl.String) for k in keys], separator="|"))

    rng = np.random.default_rng(hc["seed"])
    holdout_subjects = set()
    for value in stratum.to_series().unique().sort():
        members = subj.filter(stratum.to_series() == value)["subject_id"].to_list()
        n = int(round(len(members) * hc["frac"]))
        if n == 0:
            continue  # stratum too small to contribute; stays wholly in analysis
        holdout_subjects.update(rng.permutation(members)[:n].tolist())

    is_holdout = meta["subject_id"].is_in(list(holdout_subjects)).to_numpy()
    return np.flatnonzero(~is_holdout), np.flatnonzero(is_holdout)


def _fold_key(cfg: dict, n: int) -> str:
    c = cfg["cv"]
    return f"n{n}_k{c['n_splits']}_r{c['n_repeats']}_s{c['seed']}"


def make_folds(y: np.ndarray, groups: np.ndarray, cfg: dict) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Repeated stratified group k-fold, cached. n_repeats independent shufflings of
    the subject order, each producing n_splits folds, for n_splits * n_repeats
    train/test pairs reused verbatim by every model in every stage.
    """
    c = cfg["cv"]
    path = FOLD_CACHE / f"{_fold_key(cfg, len(y))}.npz"
    if path.exists():
        z = np.load(path)
        return [(z[f"train_{i}"], z[f"test_{i}"]) for i in range(int(z["n_folds"]))]

    folds = []
    for r in range(c["n_repeats"]):
        sgkf = StratifiedGroupKFold(n_splits=c["n_splits"], shuffle=True, random_state=c["seed"] + r)
        folds.extend(sgkf.split(np.zeros(len(y)), y, groups))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n_folds=len(folds),
             **{f"train_{i}": tr for i, (tr, _) in enumerate(folds)},
             **{f"test_{i}": te for i, (_, te) in enumerate(folds)})
    return folds


def inner_cv(cfg: dict) -> StratifiedGroupKFold:
    """
    Splitter for hyperparameter tuning. Nested inside each outer training fold
    and grouped the same way -- tuning on the outer folds would leak the test
    subjects into model selection.
    """
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cfg["cv"]["seed"])


def verify_no_subject_leak(folds, groups: np.ndarray) -> None:
    """Fail loudly if any fold shares a subject between train and test."""
    for i, (tr, te) in enumerate(folds):
        shared = set(groups[tr]) & set(groups[te])
        if shared:
            raise RuntimeError(f"fold {i} leaks {len(shared)} subject(s) across train/test")


def save_holdout(meta: pl.DataFrame, analysis_idx: np.ndarray, holdout_idx: np.ndarray) -> None:
    """
    Persist the carve-out so stages 1-4 provably reuse one holdout rather than
    redrawing it. Refuses to overwrite: a second, different holdout would
    silently invalidate the stage-5 gate.
    """
    path = FOLD_CACHE / "holdout.json"
    payload = {
        "analysis_idx": analysis_idx.tolist(),
        "holdout_idx": holdout_idx.tolist(),
        "holdout_subjects": sorted(set(meta["subject_id"].to_numpy()[holdout_idx].tolist())),
    }
    if path.exists():
        if json.loads(path.read_text())["holdout_idx"] != payload["holdout_idx"]:
            raise RuntimeError(
                f"{path} exists and disagrees with the holdout just computed. Delete it "
                "deliberately if the cohort changed -- stage 5 is invalid across a redraw."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_holdout() -> Tuple[np.ndarray, np.ndarray]:
    path = FOLD_CACHE / "holdout.json"
    if not path.exists():
        raise RuntimeError("no holdout carved yet; run stage 0 first")
    p = json.loads(path.read_text())
    return np.array(p["analysis_idx"]), np.array(p["holdout_idx"])
