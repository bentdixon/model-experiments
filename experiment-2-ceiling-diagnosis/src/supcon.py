"""
Stage 5: supervised contrastive fine-tuning (Khosla et al., 2020).

Imported only after the stage-5 gate passes. This is the one place in the
experiment where an encoder is trained, and the one place where leakage would be
easiest to introduce and hardest to notice, so the guards are explicit:

  * Batches are built at the SUBJECT level, one transcript per subject per batch.
    Two transcripts from the same subject in a batch are a positive pair that
    teaches speaker identity, not diagnosis.
  * Early stopping uses a validation split of ANALYSIS subjects. The holdout is
    not read until the final evaluation, and never influences training length.
  * The fine-tuned encoder is compared against a frozen baseline embedded at the
    SAME truncation length. Fine-tuning happens at a shorter context than
    stage 1 used, and without that matched baseline the truncation penalty and
    the fine-tuning effect would be indistinguishable.
"""
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from .data import _collect, load_config  # noqa: F401
from .report import md_table, stage_section, write_csv

# Fine-tuning configuration. Deliberately conservative: at ~1400 training
# transcripts the labels cannot constrain a multi-billion-parameter encoder, so
# only the top blocks move, with early stopping deciding the length of training.
MAX_LENGTH = 1024
BATCH_SUBJECTS = 16
TRAINABLE_BLOCKS = 2
# High enough that PATIENCE decides when to stop, not the cap. The first run
# stopped at the cap with validation AUROC still climbing, which makes the result
# a statement about the budget rather than about the objective.
EPOCHS = 40
PATIENCE = 5
LR_ENCODER = 1e-5
LR_HEAD = 1e-3
TEMPERATURE = 0.07
PROJ_DIM = 256
VAL_FRAC = 0.2
SEED = 42


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    """
    Supervised contrastive loss over L2-normalized embeddings.

    Anchors whose class is a singleton in the batch have no positive and are
    dropped rather than contributing a zero -- with 77% prevalence the minority
    class is regularly a singleton, and averaging those in would silently scale
    the loss by the batch composition instead of the objective.
    """
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)

    # log-sum-exp over all non-self entries, stabilized.
    sim = sim.masked_fill(eye, -1e9)
    log_denom = torch.logsumexp(sim, dim=1, keepdim=True)
    log_prob = sim - log_denom

    positives = (y[:, None] == y[None, :]) & ~eye
    n_pos = positives.sum(dim=1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    mean_log_prob = (log_prob * positives).sum(dim=1)[valid] / n_pos[valid]
    return -mean_log_prob.mean()


class SupConEncoder(nn.Module):
    """Frozen-below encoder with a masked-mean pool and a projection head."""

    def __init__(self, model_id: str, trainable_blocks: int):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16)
        self.backbone.gradient_checkpointing_enable()
        blocks = self._find_blocks(self.backbone)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in blocks[-trainable_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        self.n_blocks = len(blocks)
        d = self.backbone.config.hidden_size if hasattr(self.backbone.config, "hidden_size") \
            else self.backbone.config.text_config.hidden_size
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, PROJ_DIM))
        self.hidden_size = d

    @staticmethod
    def _find_blocks(model) -> nn.ModuleList:
        """
        The transformer block list, located structurally rather than by a
        hard-coded attribute path, since it sits at a different depth across
        architectures (`model.layers`, `model.language_model.layers`, ...).
        """
        best = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > 1 and name.endswith("layers"):
                if best is None or len(mod) > len(best):
                    best = mod
        if best is None:
            raise RuntimeError("could not locate the transformer block list in this backbone")
        return best

    def pooled(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, input_ids, attention_mask):
        return self.proj(self.pooled(input_ids, attention_mask).float())


def _subject_batches(subject_ids: np.ndarray, row_of_subject: dict, rng) -> list:
    """
    Batches of row indices holding at most one transcript per subject.

    Subject order is reshuffled every epoch and, for the 30 subjects with more
    than one baseline transcript, which transcript represents them is resampled.
    """
    subs = rng.permutation(subject_ids)
    rows = [int(rng.choice(row_of_subject[s])) for s in subs]
    return [rows[i:i + BATCH_SUBJECTS] for i in range(0, len(rows), BATCH_SUBJECTS)]


@torch.no_grad()
def _embed(model, tokenizer, texts, device, batch_size=8) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=MAX_LENGTH).to(device)
        out.append(model.pooled(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy())
    return np.concatenate(out)


def _probe_scores(X_tr, y_tr, X_te) -> np.ndarray:
    p = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    p.fit(X_tr, y_tr)
    return p.predict_proba(X_te)[:, 1]


def _probe_auroc(X_tr, y_tr, X_te, y_te) -> float:
    return float(roc_auc_score(y_te, _probe_scores(X_tr, y_tr, X_te)))


def paired_bootstrap(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, groups: np.ndarray,
                     n_boot: int = 5000, seed: int = 0) -> tuple:
    """
    Percentile CI for AUROC(b) - AUROC(a), resampling the holdout subjects.

    Paired and bootstrapped because the stage-5 comparison is a SINGLE split, so
    it has no fold-to-fold dispersion of its own. Judging its delta against
    stage 1's cross-validated fold standard deviation -- as the first version of
    this report did -- compares against the wrong source of variation entirely
    and will call a one-standard-error difference a result.

    Resampling is at the subject level, not the row level, for the same reason
    the folds are grouped: rows from one subject are not independent draws.
    """
    rng = np.random.default_rng(seed)
    subjects = np.unique(groups)
    rows_of = {s: np.flatnonzero(groups == s) for s in subjects}
    deltas = []
    for _ in range(n_boot):
        drawn = subjects[rng.integers(0, len(subjects), len(subjects))]
        idx = np.concatenate([rows_of[s] for s in drawn])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], s_b[idx]) - roc_auc_score(y[idx], s_a[idx]))
    d = np.array(deltas)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(d.mean())


def _site_decodability(X_tr, s_tr, X_te, s_te) -> tuple:
    """Balanced accuracy of a site probe, with its majority-class baseline."""
    p = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    p.fit(X_tr, s_tr)
    seen = np.isin(s_te, np.unique(s_tr))
    vals, counts = np.unique(s_tr, return_counts=True)
    base = np.full(seen.sum(), vals[counts.argmax()])
    return (float(balanced_accuracy_score(s_te[seen], p.predict(X_te[seen]))),
            float(balanced_accuracy_score(s_te[seen], base)))


def run_stage5(cfg, meta, analysis_idx, holdout_idx, gate, force=False) -> str:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = cfg["encoder"]["model_id"]
    rng = np.random.default_rng(SEED)

    transcripts, utterances = _collect(cfg)
    texts = [" ".join(u) for u in utterances]
    assert len(texts) == len(meta), "text list and metadata are misaligned"

    y_all = meta["label"].to_numpy()
    subj_all = meta["subject_id"].to_numpy()
    site_all = meta["site"].to_numpy()

    # Train/validation split of ANALYSIS subjects. The holdout is untouched here.
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
    tr_rel, va_rel = next(gss.split(analysis_idx, y_all[analysis_idx], subj_all[analysis_idx]))
    train_idx, val_idx = analysis_idx[tr_rel], analysis_idx[va_rel]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = SupConEncoder(model_id, TRAINABLE_BLOCKS).to(device)
    print(f"[stage5] {model.n_blocks} blocks, top {TRAINABLE_BLOCKS} trainable, d={model.hidden_size}")

    # Frozen baseline at the SAME truncation length, before any weights move.
    frozen = {
        "analysis": _embed(model, tokenizer, [texts[i] for i in analysis_idx], device),
        "holdout": _embed(model, tokenizer, [texts[i] for i in holdout_idx], device),
        "train": _embed(model, tokenizer, [texts[i] for i in train_idx], device),
        "val": _embed(model, tokenizer, [texts[i] for i in val_idx], device),
    }
    frozen_val_auroc = _probe_auroc(frozen["train"], y_all[train_idx], frozen["val"], y_all[val_idx])
    print(f"[stage5] frozen @{MAX_LENGTH} validation AUROC {frozen_val_auroc:.3f}")

    row_of_subject = {}
    for r in train_idx:
        row_of_subject.setdefault(subj_all[r], []).append(r)
    train_subjects = np.array(sorted(row_of_subject))

    params = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": LR_ENCODER},
        {"params": model.proj.parameters(), "lr": LR_HEAD},
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.01)

    history, best = [], {"epoch": 0, "auroc": frozen_val_auroc, "state": None}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for rows in _subject_batches(train_subjects, row_of_subject, rng):
            if len(rows) < 4:
                continue
            enc = tokenizer([texts[r] for r in rows], return_tensors="pt", padding=True,
                            truncation=True, max_length=MAX_LENGTH).to(device)
            z = model(enc["input_ids"], enc["attention_mask"])
            loss = supcon_loss(z, torch.tensor(y_all[rows], device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(float(loss))

        # Early stopping on a probe fit to the fine-tuned TRAIN embeddings and
        # scored on the validation subjects -- the quantity stage 1 measured, not
        # the contrastive loss, which can fall while the probe gets no better.
        Xtr = _embed(model, tokenizer, [texts[i] for i in train_idx], device)
        Xva = _embed(model, tokenizer, [texts[i] for i in val_idx], device)
        auroc = _probe_auroc(Xtr, y_all[train_idx], Xva, y_all[val_idx])
        history.append({"epoch": epoch, "supcon_loss": round(float(np.mean(losses)), 4),
                        "val_auroc": round(auroc, 4)})
        print(f"[stage5] epoch {epoch}: loss {np.mean(losses):.4f}  val AUROC {auroc:.4f}")

        if auroc > best["auroc"]:
            best = {"epoch": epoch, "auroc": auroc,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= PATIENCE:
            print(f"[stage5] early stop at epoch {epoch}")
            break

    selected_epoch = best["epoch"]
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    # ---- final evaluation on the untouched holdout ------------------------
    tuned_analysis = _embed(model, tokenizer, [texts[i] for i in analysis_idx], device)
    tuned_holdout = _embed(model, tokenizer, [texts[i] for i in holdout_idx], device)

    ya, yh = y_all[analysis_idx], y_all[holdout_idx]
    s_frozen = _probe_scores(frozen["analysis"], ya, frozen["holdout"])
    s_tuned = _probe_scores(tuned_analysis, ya, tuned_holdout)
    lo, hi, boot_mean = paired_bootstrap(yh, s_frozen, s_tuned, subj_all[holdout_idx])
    results = pl.DataFrame([
        {"representation": f"frozen @{MAX_LENGTH} (matched baseline)",
         "holdout_auroc": round(float(roc_auc_score(yh, s_frozen)), 4)},
        {"representation": f"supcon fine-tuned @{MAX_LENGTH}",
         "holdout_auroc": round(float(roc_auc_score(yh, s_tuned)), 4)},
    ])

    # Did fine-tuning make the confound MORE decodable? The plan's predicted
    # failure mode, tested directly rather than assumed away.
    sa, sh = site_all[analysis_idx], site_all[holdout_idx]
    f_site, f_base = _site_decodability(frozen["analysis"], sa, frozen["holdout"], sh)
    t_site, _ = _site_decodability(tuned_analysis, sa, tuned_holdout, sh)
    nuisance = pl.DataFrame([
        {"representation": "frozen", "site_balanced_accuracy": round(f_site, 4),
         "majority_baseline": round(f_base, 4)},
        {"representation": "supcon fine-tuned", "site_balanced_accuracy": round(t_site, 4),
         "majority_baseline": round(f_base, 4)},
    ])

    hist = pl.DataFrame(history)
    write_csv(hist, "stage5", "training_history", force=force)
    write_csv(results, "stage5", "holdout_results", force=force)
    write_csv(nuisance, "stage5", "nuisance_after_finetune", force=force)

    frozen_auroc = float(results["holdout_auroc"][0])
    tuned_auroc = float(results["holdout_auroc"][1])
    delta = tuned_auroc - frozen_auroc

    # The CI, not the point estimate, decides. A delta whose interval straddles
    # zero is consistent with no effect however large it looks.
    if lo <= 0 <= hi:
        verdict = (
            f"Fine-tuning changed holdout AUROC by {delta:+.3f} ({frozen_auroc:.3f} -> "
            f"{tuned_auroc:.3f}), 95% CI [{lo:+.3f}, {hi:+.3f}] over 5000 bootstrap resamples "
            "of the holdout. **The interval contains zero, so this is not a demonstrated "
            "gain.** The outcome predicted in advance -- that supervised contrastive "
            "fine-tuning ties or underperforms the regularized linear baseline at this sample "
            "size -- is consistent with what happened."
        )
    elif lo > 0:
        verdict = (
            f"Fine-tuning improved holdout AUROC by {delta:+.3f} ({frozen_auroc:.3f} -> "
            f"{tuned_auroc:.3f}), 95% CI [{lo:+.3f}, {hi:+.3f}], entirely above zero. "
            "**This falsifies the prediction stated in advance.** Note the comparison is still "
            "a single split of 362 transcripts, so the interval is the honest precision here."
        )
    else:
        verdict = (
            f"Fine-tuning REDUCED holdout AUROC by {delta:+.3f} ({frozen_auroc:.3f} -> "
            f"{tuned_auroc:.3f}), 95% CI [{lo:+.3f}, {hi:+.3f}], entirely below zero. "
            "Fine-tuning actively hurt."
        )

    confound = (
        f"Site decodability moved from {f_site:.3f} to {t_site:.3f} (majority baseline "
        f"{f_base:.3f}). "
        + ("**Fine-tuning made the confound more decodable**, the failure mode flagged in "
           "advance: the encoder spent its capacity on site identity."
           if t_site > f_site + 0.02 else
           "Fine-tuning did not make site more decodable, so the encoder did not visibly "
           "collapse onto the confound.")
    )

    hit_cap = len(history) >= EPOCHS
    epoch_note = (
        f"Selected epoch: **{selected_epoch}** of {len(history)} run "
        f"(cap {EPOCHS}, patience {PATIENCE}). "
        + ("Epoch 0 means no epoch beat the frozen baseline on validation -- the objective "
           "never learned anything useful."
           if selected_epoch == 0 else
           "Epoch 1 being selected would indicate the objective is not learning; it was not."
           if selected_epoch == 1 else "")
        + (" **Training stopped at the epoch cap with validation still improving, so this "
           "is a statement about the budget, not the objective.**" if hit_cap else
           " Early stopping bound before the cap, so the run is converged.")
    )

    return stage_section(
        "stage5", "Stage 5: supervised contrastive fine-tuning",
        "Would learning a new representation help?",
        [
            ("Gate", gate),
            ("Setup",
             f"`{model_id}`, top {TRAINABLE_BLOCKS} of {model.n_blocks} blocks trainable, "
             f"max_length {MAX_LENGTH}, batches of {BATCH_SUBJECTS} subjects (one transcript "
             f"per subject), temperature {TEMPERATURE}. Trained on "
             f"{len(train_idx)} transcripts, validated on {len(val_idx)}, evaluated on "
             f"{len(holdout_idx)} holdout transcripts from "
             f"{len(set(subj_all[holdout_idx]))} subjects never seen in stages 1-4."),
            ("Training history", hist),
            ("", epoch_note),
            ("Holdout results (single split, not cross-validated)", results),
            ("", verdict),
            ("Did it fit the confound?", nuisance),
            ("", confound),
            ("Caveat",
             f"The frozen baseline here is embedded at max_length {MAX_LENGTH}, not the 8192 "
             "used in stages 1-4, so it is lower than the stage-1 number by construction. The "
             "matched comparison is the two rows above; the stage-1 figure is not the "
             "counterfactual for this stage."),
        ],
    )
