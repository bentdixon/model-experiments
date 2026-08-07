"""
Shared train / split / threshold / metrics / reporting utilities for the
CHR-vs-HC classifiers.

Every classifier script (mean-pool, attention-pool, multi-head attention-pool,
and their FFN-head variants) differs only in (a) how a patient is featurized —
one dense vector vs a ragged set of per-utterance vectors — and (b) the head
architecture. Everything else (seeding, the frozen embedder, the embedding
caches, the stratified split, the training loop, the threshold tuning, the
metrics, the reporting and the saved artifacts) is identical and lives here so
the variants stay consistent and future scripts can reuse it.

Unified head contract
---------------------
A head takes ONE patient's features and returns a ``(1,)`` logit:
  - dense models pass a ``(d,)`` vector,
  - ragged models pass an ``(n_i, d)`` matrix.
This single contract lets one training/eval loop serve all variants. The
per-patient feature collection is either a ``(N, d)`` tensor (indexed row-wise)
or a Python list of tensors; both index as ``feats[i]``.
"""
import os
import csv
import json
import random
import hashlib
import argparse
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    f1_score,
)

import matplotlib
matplotlib.use("Agg")  # headless: no display on the GPU cluster
import matplotlib.pyplot as plt

# A per-patient feature collection: a dense (N, d) tensor or a ragged list.
Feats = Union[torch.Tensor, List[torch.Tensor]]


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Transcript source fingerprint (for cache invalidation)
# ----------------------------------------------------------------------
def dir_fingerprint(transcript_dir: str) -> str:
    """
    Hash of the transcript source: the directory path plus a sorted listing of
    (relative filename, size) for every file under it. Changes if the directory
    path changes, or if files are added/removed/renamed/resized. Does NOT detect
    an edit that leaves a filename and byte-size unchanged.
    """
    entries = [transcript_dir]
    for root, _, files in os.walk(transcript_dir):
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, transcript_dir)
            entries.append(f"{rel}:{os.path.getsize(full)}")
    blob = "\n".join(sorted(entries)).encode()
    return hashlib.sha256(blob).hexdigest()


# ----------------------------------------------------------------------
# Embedding caches
# ----------------------------------------------------------------------
# All caches live under <repo root>/embeddings_cache, anchored to this file so
# the same cache is found no matter which directory a script is launched from.
# Each (model, featurization, max_length) combination gets its own directory,
# so scripts using different models never share, invalidate or wipe each
# other's caches. The manifest inside each directory still records the full
# config and a source-directory fingerprint as the final validity check.
#
# Two layouts are supported, matching the two featurizations:
#   dense  -- one (N, d) tensor for the whole cohort (mean-pool scripts)
#   ragged -- one (n_i, d) tensor per patient (attention-pool scripts)
def _find_repo_root(start: str) -> str:
    """Walk up from ``start`` to the directory containing the repo marker
    (``pyproject.toml``). This anchors the on-disk caches and results to the
    TRUE repo root no matter how deeply this module is nested (e.g. after the
    scripts move under experiment-1/), so the 12 GB embedding cache is never
    orphaned or rebuilt. Falls back to the parent of this file's directory --
    the original behavior -- if no marker is found."""
    d = os.path.dirname(os.path.abspath(start))
    while True:
        if os.path.exists(os.path.join(d, "pyproject.toml")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.normpath(
                os.path.join(os.path.dirname(os.path.abspath(start)), os.pardir)
            )
        d = parent


_REPO_ROOT = _find_repo_root(__file__)
_CACHE_ROOT = os.path.join(_REPO_ROOT, "embeddings_cache")


def _model_slug(model_id: str) -> str:
    """Filesystem-safe directory name for a Hugging Face model id."""
    return model_id.replace("/", "--")


def embedding_cache_dir(
    model_id: str, kind: str, max_length: int, language: Optional[str] = None
) -> str:
    """
    Cache directory for one (model, featurization, max_length[, language])
    combination. ``kind`` names the featurization granularity, e.g. "transcript"
    for one vector per patient or "utterance" for one vector per utterance.
    ``language`` (e.g. "en") restricts the cohort to one language; when set it is
    appended as ``__lang-<code>`` so a language-filtered cache never collides
    with the full-cohort cache. ``language=None`` reproduces the original path.
    """
    name = f"{_model_slug(model_id)}__{kind}__len{max_length}"
    if language:
        name += f"__lang-{language}"
    return os.path.join(_CACHE_ROOT, name)


def _manifest_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "manifest.json")


def _patient_path(cache_dir: str, idx: int) -> str:
    return os.path.join(cache_dir, f"patient_{idx:05d}.pt")


def _read_manifest(cache_dir: str) -> Optional[dict]:
    mp = _manifest_path(cache_dir)
    if not os.path.exists(mp):
        return None
    with open(mp) as f:
        return json.load(f)


def _write_manifest(cache_dir: str, config: dict, fingerprint: str, n_patients: int) -> None:
    with open(_manifest_path(cache_dir), "w") as f:
        json.dump(
            {"config": config, "n_patients": n_patients, "dir_fingerprint": fingerprint},
            f,
            indent=2,
        )


def _configs_match(stored: Optional[dict], expected: dict) -> bool:
    """
    Compare cache configs treating an absent key as equivalent to a None value.
    Adding an optional field (e.g. "language": None for the full cohort) must not
    invalidate caches written before that field existed -- matching the documented
    intent that language=None leaves existing caches unchanged. A non-None value
    still has to match exactly (a full-cohort config never validates a "language":
    "en" cache, and vice versa).
    """
    if stored is None:
        return False
    drop_none = lambda d: {k: v for k, v in d.items() if v is not None}
    return drop_none(stored) == drop_none(expected)


def load_dense_cache(
    cache_dir: str, config: dict, fingerprint: str
) -> Optional[Tuple[torch.Tensor, np.ndarray]]:
    """(X, y) if the cache matches this config and source directory, else None."""
    m = _read_manifest(cache_dir)
    data = os.path.join(cache_dir, "embeddings.pt")
    if (
        m is None
        or not _configs_match(m.get("config"), config)
        or m.get("dir_fingerprint") != fingerprint
        or not os.path.exists(data)
    ):
        return None
    rec = torch.load(data)
    return rec["X"], rec["y"].numpy()


def save_dense_cache(
    cache_dir: str, config: dict, fingerprint: str, X: torch.Tensor, y: np.ndarray
) -> None:
    """Data is written before the manifest so a crash never leaves a 'valid' cache."""
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(
        {"X": X.clone(), "y": torch.from_numpy(y)},  # clone: drop shared storage
        os.path.join(cache_dir, "embeddings.pt"),
    )
    _write_manifest(cache_dir, config, fingerprint, len(y))


def load_ragged_cache(
    cache_dir: str, config: dict, fingerprint: str, n_patients: int
) -> Optional[Tuple[List[torch.Tensor], np.ndarray]]:
    """(H_list, y) if the cache matches this config, source and count, else None."""
    m = _read_manifest(cache_dir)
    if (
        m is None
        or not _configs_match(m.get("config"), config)
        or m.get("n_patients") != n_patients
        or m.get("dir_fingerprint") != fingerprint
        or not all(os.path.exists(_patient_path(cache_dir, i)) for i in range(n_patients))
    ):
        return None
    H_list, labels = [], []
    for i in range(n_patients):
        rec = torch.load(_patient_path(cache_dir, i))
        H_list.append(rec["embeddings"])
        labels.append(rec["label"])
    return H_list, np.array(labels, dtype=np.float32)


def begin_ragged_cache(cache_dir: str) -> None:
    """
    Prepare for a rebuild: drop the manifest first (so an interrupted rebuild
    can never validate), then wipe stale patient files so a new source
    directory never silently reuses old embeddings.
    """
    os.makedirs(cache_dir, exist_ok=True)
    mp = _manifest_path(cache_dir)
    if os.path.exists(mp):
        os.remove(mp)
    for fname in os.listdir(cache_dir):
        if fname.startswith("patient_") and fname.endswith(".pt"):
            os.remove(os.path.join(cache_dir, fname))


def save_ragged_patient(cache_dir: str, idx: int, H: torch.Tensor, label: int) -> None:
    torch.save(
        {"embeddings": H.clone(), "label": int(label)},  # clone: drop shared storage
        _patient_path(cache_dir, idx),
    )


def finalize_ragged_cache(
    cache_dir: str, config: dict, fingerprint: str, n_patients: int
) -> None:
    """Write the manifest only after every patient file exists."""
    _write_manifest(cache_dir, config, fingerprint, n_patients)


# ----------------------------------------------------------------------
# Frozen HF embedder
# ----------------------------------------------------------------------
class HFEmbedder:
    """
    Frozen Hugging Face base model used as a feature extractor. Turns a list of
    strings into one vector each. Model-agnostic: any ``AutoModel`` backbone works.

    ``pooling`` selects how a string's token hidden states collapse to one vector:
      "mean"  -> masked mean over every real (non-padding) token (default; the
                 original baseline).
      "last"  -> the hidden state of the LAST real token. For a causal decoder
                 this is the only position that has attended to the whole
                 sequence, so it is the natural summary (Suganthan et al. 2025).
      "lastk" -> mean of the final ``last_k`` real tokens (a small tail window;
                 tests whether the tail carries more signal than the last token
                 alone).
    To make "last"/"lastk" indexing deterministic the tokenizer is forced to
    right-padding, so the real tokens always occupy ``[0, length)`` and the last
    real token sits at ``length - 1``. Mean-pooling is padding-side invariant, so
    forcing right padding never changes existing mean caches.

    The same method serves both featurizations: the transcript models pass one
    joined string per patient (so the whole batch is the cohort), the attention
    models pass one patient's utterances at a time.

    ``load_mode`` controls how the backbone is loaded:
      "bf16"  -> full-precision weights on a single device (small models).
      "8bit"  -> bitsandbytes LLM.int8 (~half the bf16 footprint).
      "4bit"  -> bitsandbytes NF4 (~a quarter), bf16 compute.
    Quantized modes use ``device_map`` placement (no ``.to()``), which lets large
    backbones (e.g. Llama-3.1-70B) fit a single H200. Quantization is negligible
    for frozen pooled embeddings.
    """

    def __init__(self, model_id: str, device: str, max_length: int,
                 load_mode: str = "bf16", pooling: str = "mean", last_k: int = 16):
        if pooling not in ("mean", "last", "lastk"):
            raise ValueError(f"unknown pooling: {pooling!r} (expected mean/last/lastk)")
        self.device = device
        self.max_length = max_length
        self.pooling = pooling
        self.last_k = last_k
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Deterministic last-token indexing: real tokens fill [0, length), so the
        # last real token is at length-1 and any padding sits harmlessly after it
        # (a causal decoder's last real token never attends to later pad tokens).
        self.tokenizer.padding_side = "right"
        # Many decoder tokenizers (e.g. Llama) ship without a pad token; padding=True
        # batching needs one. Padding is masked / indexed out, so reusing eos as pad
        # does not affect the embeddings.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if load_mode == "bf16":
            self.model = AutoModel.from_pretrained(model_id, dtype="auto").to(device)
        elif load_mode in ("8bit", "4bit"):
            if load_mode == "8bit":
                bnb = BitsAndBytesConfig(load_in_8bit=True)
            else:
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            # quantized models are placed by device_map and must NOT be .to()'d
            self.model = AutoModel.from_pretrained(
                model_id,
                quantization_config=bnb,
                device_map={"": 0},
                dtype=torch.bfloat16,
            )
        else:
            raise ValueError(f"unknown load_mode: {load_mode!r} (expected bf16/8bit/4bit)")

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @torch.no_grad()
    def _embed_batch(self, texts: List[str]) -> torch.Tensor:
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.model.device)

        out = self.model(**enc)
        last = out.last_hidden_state                              # (B, seq, d)
        attn = enc["attention_mask"]                              # (B, seq)

        if self.pooling == "mean":
            mask = attn.unsqueeze(-1).to(last.dtype)              # (B, seq, 1)
            summed = (last * mask).sum(dim=1)                     # (B, d)
            counts = mask.sum(dim=1).clamp(min=1)                 # (B, 1)
            return (summed / counts).float().cpu()

        # right-padded, so real tokens occupy [0, length); length-1 is the last one
        lengths = attn.sum(dim=1)                                 # (B,) real-token counts
        if self.pooling == "last":
            idx = (lengths - 1).clamp(min=0)                     # (B,)
            gathered = last[torch.arange(last.shape[0]), idx]    # (B, d)
            return gathered.float().cpu()

        # "lastk": mean of the final k real tokens (k clamped to each row's length)
        vecs = []
        for b in range(last.shape[0]):
            L = int(lengths[b].item())
            k = min(self.last_k, max(L, 1))
            vecs.append(last[b, L - k:L].mean(dim=0))
        return torch.stack(vecs).float().cpu()

    @torch.no_grad()
    def embed(self, texts: List[str], batch_size: int) -> torch.Tensor:
        """
        Embed a list of strings. Length-sorted internally to keep padding (and
        therefore memory) roughly flat across batches, then restored to original
        order. Returns (len(texts), hidden_size) float32 on CPU.
        """
        n = len(texts)
        if n == 0:
            return torch.empty(0, self.hidden_size)
        lengths = [
            len(self.tokenizer(t, truncation=True, max_length=self.max_length)["input_ids"])
            for t in texts
        ]
        order = sorted(range(n), key=lambda i: lengths[i])
        inv = [0] * n
        for new_pos, old_idx in enumerate(order):
            inv[old_idx] = new_pos

        sorted_texts = [texts[i] for i in order]
        chunks = []
        for i in range(0, n, batch_size):
            chunks.append(self._embed_batch(sorted_texts[i : i + batch_size]))
        emb = torch.cat(chunks, dim=0)
        return emb[inv].contiguous()


# ----------------------------------------------------------------------
# Runtime args (model swap / loading)
# ----------------------------------------------------------------------
def parse_runtime_args(
    default_model: str,
    default_extract_batch: int,
    default_gpu: int,
    default_max_length: int,
    default_seed: int,
    default_patience: int = 5,
) -> argparse.Namespace:
    """
    Common CLI surface shared by every classifier script, so the frozen backbone
    and key hyperparameters can be swapped per run without editing code.
    Defaults preserve each script's original constants, so a no-arg run
    reproduces the prior behavior.

      --model          HF model id for the frozen embedder.
      --load-mode      bf16 | 8bit | 4bit  (see HFEmbedder).
      --extract-batch  texts per forward pass during one-time extraction.
      --gpu            CUDA device index.
      --max-length     token truncation limit (per utterance or per transcript,
                       matching the script's featurization). Selects its own
                       embedding cache and results subdirectory.
      --seed           split + training seed. Caches are seed-independent, so
                       extra seeds only pay for head training.
      --language       restrict the cohort to one language (e.g. "en"); omit for
                       all languages. Selects its own embedding cache
                       (__lang-<code>) and results tree (results_<code>/).
      --patience       early-stop after this many epochs without train-loss
                       improvement (0 disables; see train_head).
    """
    try:
        from labl.data.langs import Language
        lang_choices = [l.name for l in Language]
    except Exception:
        lang_choices = None
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=default_model,
                   help="HF model id for the frozen embedder")
    p.add_argument("--load-mode", default="bf16", choices=["bf16", "8bit", "4bit"],
                   help="how to load the backbone (quantize large models to fit)")
    p.add_argument("--extract-batch", type=int, default=default_extract_batch,
                   help="texts per forward pass during embedding extraction")
    p.add_argument("--gpu", type=int, default=default_gpu,
                   help="CUDA device index")
    p.add_argument("--max-length", type=int, default=default_max_length,
                   help="token truncation limit for the script's featurization")
    p.add_argument("--seed", type=int, default=default_seed,
                   help="split + training seed")
    p.add_argument("--language", default=None, choices=lang_choices,
                   help="restrict cohort to one language code (e.g. 'en'); "
                        "omit for all languages")
    p.add_argument("--patience", type=int, default=default_patience,
                   help="early-stop after this many epochs without train-loss "
                        "improvement (0 disables)")
    return p.parse_args()


# ----------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------
def stratified_split(
    y: np.ndarray, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stratified + shuffled split over sample indices. stratify=y keeps the
    CHR/HC ratio matched across train and test; the same seed gives the same
    split across all scripts so their results are comparable.
    Returns (train_idx, test_idx).
    """
    idx = np.arange(len(y))
    return train_test_split(
        idx, test_size=test_size, stratify=y, shuffle=True, random_state=seed
    )


def take(feats: Feats, idx: np.ndarray) -> Feats:
    """Select a subset of patients, preserving the dense-tensor / ragged-list type."""
    if isinstance(feats, torch.Tensor):
        return feats[idx]
    return [feats[i] for i in idx]


# ----------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------
def _forward_logits(head: nn.Module, feats: Feats, device: str) -> torch.Tensor:
    """Run the head over every patient (eval, no grad). Returns (N,) logits on device."""
    head.eval()
    logits = []
    with torch.no_grad():
        for i in range(len(feats)):
            logits.append(head(feats[i].to(device)).reshape(()))
    if not logits:
        return torch.empty(0, device=device)
    return torch.stack(logits)


def _eval_split(
    head: nn.Module,
    feats: Feats,
    y: np.ndarray,
    loss_fn: nn.Module,
    device: str,
) -> Tuple[float, float]:
    """Loss (under loss_fn) and accuracy at the fixed 0.5 cutoff for one split."""
    logits = _forward_logits(head, feats, device)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32), device=device)
    loss = float(loss_fn(logits, y_t).item())
    probs = torch.sigmoid(logits).cpu().numpy()
    acc = float(((probs >= 0.5).astype(int) == np.asarray(y).astype(int)).mean())
    return loss, acc


def train_head(
    head: nn.Module,
    train_feats: Feats,
    y_train: np.ndarray,
    test_feats: Feats,
    y_test: np.ndarray,
    device: str,
    *,
    epochs: int,
    lr: float,
    accum_steps: int,
    patience: int = 0,
    use_class_weight: bool = True,
) -> dict:
    """
    Train a head with one patient per step and gradient accumulation every
    ``accum_steps`` patients (flushing any remainder at the epoch end), which
    simulates a batch of that size. With ``use_class_weight`` the loss uses
    ``pos_weight = #HC / #CHR`` (computed from y_train) so the majority class
    stops dominating.

    After every epoch the TRAIN and TEST splits are evaluated with no gradient
    so the returned history can be plotted as loss/accuracy vs epoch. The TEST
    split is monitoring only — never used for model selection or early stopping.

    With ``patience`` > 0, training stops once TRAIN loss has gone ``patience``
    consecutive epochs without a new best (0 disables). Train loss is the
    monitor because there is no validation split: stopping on test loss would
    leak the test set into model selection and bias its reported metrics. This
    therefore detects convergence (loss plateau), not overfitting.

    Returns history:
      {"epoch", "train_loss", "test_loss", "train_acc", "test_acc"} (lists).
    """
    head.to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=lr)

    if use_class_weight:
        n_pos = float((np.asarray(y_train) == 1).sum())
        n_neg = float((np.asarray(y_train) == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    else:
        pos_weight = None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = len(train_feats)
    idx = list(range(n))
    history = {
        "epoch": [], "train_loss": [], "test_loss": [],
        "train_acc": [], "test_acc": [],
    }
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(epochs):
        head.train()
        random.shuffle(idx)
        optim.zero_grad()
        for step, i in enumerate(idx):
            feat = train_feats[i].to(device)
            yi = torch.tensor([float(y_train[i])], device=device)
            logit = head(feat)                                   # (1,)
            # divide by accum_steps so accumulated grads average (not sum) over
            # the simulated batch, keeping the effective LR independent of it
            loss = loss_fn(logit, yi) / accum_steps
            loss.backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == n:
                optim.step()
                optim.zero_grad()

        tr_loss, tr_acc = _eval_split(head, train_feats, y_train, loss_fn, device)
        te_loss, te_acc = _eval_split(head, test_feats, y_test, loss_fn, device)
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)
        print(
            f"epoch {epoch + 1:02d}/{epochs}  "
            f"train_loss={tr_loss:.4f} test_loss={te_loss:.4f}  "
            f"train_acc={tr_acc:.3f} test_acc={te_acc:.3f}"
        )

        if patience > 0:
            if tr_loss < best_loss:
                best_loss = tr_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(
                        f"early stop at epoch {epoch + 1}: train loss has not "
                        f"improved in {patience} epochs"
                    )
                    break

    return history


@torch.no_grad()
def predict_probs(head: nn.Module, feats: Feats, device: str) -> np.ndarray:
    """P(CHR) per patient."""
    return torch.sigmoid(_forward_logits(head, feats, device)).cpu().numpy()


# ----------------------------------------------------------------------
# Threshold tuning
# ----------------------------------------------------------------------
def select_threshold(
    probs: np.ndarray,
    y: np.ndarray,
    criterion: str,
    hc_recall_floor: float = 0.50,
) -> float:
    """
    Derive a decision threshold from probabilities and labels. Call this on the
    TRAIN set only, then freeze the returned value for test evaluation.

    probs: P(CHR) per sample.  y: 0=HC, 1=CHR.
    Returns a scalar threshold t; predict CHR when P(CHR) >= t.

    Criteria:
      "f1"               max CHR F1.
      "youden"           max (TPR - FPR), i.e. CHR recall + HC recall - 1.
      "chr_recall_floor" max CHR recall subject to HC recall >= floor; among
                         thresholds meeting the floor, the lowest t (most CHR
                         caught). Falls back to the floor-maximizing t if none
                         meet it.
    """
    candidates = np.linspace(0.01, 0.99, 99)
    chr_true = (y == 1)
    hc_true = (y == 0)

    def chr_recall(t):
        return ((probs >= t) & chr_true).sum() / max(chr_true.sum(), 1)

    def hc_recall(t):
        return ((probs < t) & hc_true).sum() / max(hc_true.sum(), 1)

    if criterion == "f1":
        scores = [f1_score(y, (probs >= t).astype(int), zero_division=0) for t in candidates]
        return float(candidates[int(np.argmax(scores))])

    if criterion == "youden":
        scores = [chr_recall(t) + hc_recall(t) - 1.0 for t in candidates]
        return float(candidates[int(np.argmax(scores))])

    if criterion == "chr_recall_floor":
        meeting = [t for t in candidates if hc_recall(t) >= hc_recall_floor]
        if meeting:
            return float(min(meeting))
        return float(candidates[int(np.argmax([hc_recall(t) for t in candidates]))])

    raise ValueError(f"unknown THRESHOLD_CRITERION: {criterion}")


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def compute_metrics(probs: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """
    probs are P(label==1) = P(CHR). Threshold-free metrics (AUROC, both AUPRCs)
    ignore `threshold`; the P/R/F1 rows use it.

    AUPRC is reported for BOTH classes, each against its own prevalence baseline:
      - CHR-AUPRC is the clinical target (detecting clinical high risk).
      - HC-AUPRC is the honesty check: HC is the minority, so this collapses if
        the model defaults to the CHR majority. High CHR-AUPRC with near-baseline
        HC-AUPRC means the model is riding the class prior, not discriminating.
    """
    y = np.asarray(y).astype(int)
    preds = (probs >= threshold).astype(int)

    auprc_chr = average_precision_score((y == 1).astype(int), probs)
    auprc_hc = average_precision_score((y == 0).astype(int), 1.0 - probs)

    prec, rec, f1, support = precision_recall_fscore_support(
        y, preds, labels=[0, 1], zero_division=0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, preds)),
        "auroc": float(roc_auc_score(y, probs)),
        "auprc": {
            "CHR": {"score": float(auprc_chr), "baseline": float((y == 1).mean())},
            "HC": {"score": float(auprc_hc), "baseline": float((y == 0).mean())},
        },
        "per_class": {
            "HC": {"precision": float(prec[0]), "recall": float(rec[0]),
                   "f1": float(f1[0]), "n": int(support[0])},
            "CHR": {"precision": float(prec[1]), "recall": float(rec[1]),
                    "f1": float(f1[1]), "n": int(support[1])},
        },
    }


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def format_report(m_default: dict, m_tuned: dict, n: int, criterion: str) -> str:
    """
    Human-readable test report. Threshold-free metrics (AUROC, both AUPRCs) are
    printed once; the per-class P/R/F1 block is shown for both the default 0.5
    cutoff and the train-tuned threshold.
    """
    lines = []
    lines.append("=" * 56)
    lines.append(f"TEST METRICS  (n={n})")
    lines.append("=" * 56)
    lines.append(f"AUROC      {m_default['auroc']:.3f}   (threshold-free)")
    for cls in ("CHR", "HC"):
        a = m_default["auprc"][cls]
        note = "(clinical target)" if cls == "CHR" else "(honesty check)"
        lines.append(
            f"AUPRC {cls:>3}  {a['score']:.3f}   [baseline {a['baseline']:.3f}]  {note}"
        )
    lines.append("-" * 56)

    for tag, m in (
        ("threshold = 0.500 (default)", m_default),
        (f"threshold = {m_tuned['threshold']:.3f} (tuned: {criterion})", m_tuned),
    ):
        lines.append(tag)
        lines.append(f"  accuracy {m['accuracy']:.3f}")
        for cls in ("CHR", "HC"):
            c = m["per_class"][cls]
            lines.append(
                f"  {cls:>3}  P={c['precision']:.3f}  R={c['recall']:.3f}  "
                f"F1={c['f1']:.3f}  (n={c['n']})"
            )
        lines.append("-" * 56)
    lines.append("=" * 56)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def plot_loss(history: dict, out_path: str) -> None:
    """Train vs test loss over epochs."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["test_loss"], label="test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss (class-weighted)")
    ax.set_title("Training / test loss over epochs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_accuracy(history: dict, out_path: str) -> None:
    """Train vs test accuracy (at the 0.5 cutoff) over epochs."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_acc"], label="train")
    ax.plot(history["epoch"], history["test_acc"], label="test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy @ 0.5")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Training / test accuracy over epochs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_metrics_bar(m_default: dict, m_tuned: dict, out_path: str) -> None:
    """
    Final test-set performance. Threshold-free bars (AUROC, both AUPRCs with
    their prevalence baselines) plus per-class F1 / recall at the tuned cutoff.
    """
    labels = [
        "AUROC", "AUPRC\nCHR", "AUPRC\nHC",
        "acc", "F1\nCHR", "F1\nHC", "recall\nCHR", "recall\nHC",
    ]
    values = [
        m_default["auroc"],
        m_default["auprc"]["CHR"]["score"],
        m_default["auprc"]["HC"]["score"],
        m_tuned["accuracy"],
        m_tuned["per_class"]["CHR"]["f1"],
        m_tuned["per_class"]["HC"]["f1"],
        m_tuned["per_class"]["CHR"]["recall"],
        m_tuned["per_class"]["HC"]["recall"],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color="#4c72b0")

    # prevalence baselines for the two AUPRC bars, for honest reading
    for i, cls in ((1, "CHR"), (2, "HC")):
        base = m_default["auprc"][cls]["baseline"]
        ax.hlines(base, x[i] - 0.4, x[i] + 0.4, color="crimson",
                  linestyles="dashed", linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("score")
    ax.set_title(
        f"Test performance  (tuned threshold = {m_tuned['threshold']:.3f}; "
        "dashed = AUPRC baseline)"
    )
    for rect, v in zip(bars, values):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.02,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------
def _results_root(language: Optional[str] = None) -> str:
    """Top-level results directory; a language filter gets its own tree
    (``results_<code>``) so it never overwrites the full-cohort results."""
    return "results" if not language else f"results_{language}"


def results_dir(
    model_id: str, model_name: str, max_length: int, seed: int,
    language: Optional[str] = None,
) -> str:
    """
    Output directory for one (model, classifier variant, max_length, seed) run,
    e.g. results/google--gemma-4-E2B/mean_pool/len8192_seed42. Keying the path
    by the full run config means hyperparameter variations never overwrite each
    other's results; anchored to the repo root so the location does not depend
    on the CWD. A ``language`` filter routes the run under ``results_<code>/`` so
    English-only and full-cohort sweeps stay separate (the summary CSV, derived
    two levels up from this path, follows automatically).
    """
    return os.path.join(
        _REPO_ROOT, _results_root(language), _model_slug(model_id), model_name,
        f"len{max_length}_seed{seed}",
    )


# Canonical row order for the per-model summary CSV. Methodologies not listed
# here (e.g. future variants) sort after these, alphabetically.
METHOD_ORDER = [
    "mean_pool",
    "mean_pool_ffn",
    "last_token",
    "last_token_dropout",
    "last_k",
    "attention_pool",
    "attention_pool_multihead",
    "attention_pool_ffn",
    "attention_pool_multihead_ffn",
]

# One flat row per (methodology, max_length, seed) run. "default" = fixed 0.5
# cutoff, "tuned" = the train-derived threshold; AUROC/AUPRC are threshold-free
# so appear once.
SUMMARY_FIELDS = [
    "methodology", "max_length", "seed",
    "auroc",
    "auprc_chr", "auprc_chr_baseline",
    "auprc_hc", "auprc_hc_baseline",
    "accuracy_default",
    "chr_precision_default", "chr_recall_default", "chr_f1_default",
    "hc_precision_default", "hc_recall_default", "hc_f1_default",
    "threshold_tuned", "threshold_criterion",
    "accuracy_tuned",
    "chr_precision_tuned", "chr_recall_tuned", "chr_f1_tuned",
    "hc_precision_tuned", "hc_recall_tuned", "hc_f1_tuned",
    "n_train", "n_test",
]


def summary_csv_path(model_id: str, language: Optional[str] = None) -> str:
    """Per-model summary CSV, sitting above the per-methodology subdirectories."""
    return os.path.join(
        _REPO_ROOT, _results_root(language), _model_slug(model_id), "summary.csv"
    )


def _summary_row(
    methodology: str,
    config: dict,
    m_default: dict,
    m_tuned: dict,
    n_train: int,
    n_test: int,
    criterion: str,
) -> dict:
    def cls(m, c, k):
        return f"{m['per_class'][c][k]:.4f}"

    return {
        "methodology": methodology,
        "max_length": str(config.get("max_length", "")),
        "seed": str(config.get("seed", "")),
        "auroc": f"{m_default['auroc']:.4f}",
        "auprc_chr": f"{m_default['auprc']['CHR']['score']:.4f}",
        "auprc_chr_baseline": f"{m_default['auprc']['CHR']['baseline']:.4f}",
        "auprc_hc": f"{m_default['auprc']['HC']['score']:.4f}",
        "auprc_hc_baseline": f"{m_default['auprc']['HC']['baseline']:.4f}",
        "accuracy_default": f"{m_default['accuracy']:.4f}",
        "chr_precision_default": cls(m_default, "CHR", "precision"),
        "chr_recall_default": cls(m_default, "CHR", "recall"),
        "chr_f1_default": cls(m_default, "CHR", "f1"),
        "hc_precision_default": cls(m_default, "HC", "precision"),
        "hc_recall_default": cls(m_default, "HC", "recall"),
        "hc_f1_default": cls(m_default, "HC", "f1"),
        "threshold_tuned": f"{m_tuned['threshold']:.3f}",
        "threshold_criterion": criterion,
        "accuracy_tuned": f"{m_tuned['accuracy']:.4f}",
        "chr_precision_tuned": cls(m_tuned, "CHR", "precision"),
        "chr_recall_tuned": cls(m_tuned, "CHR", "recall"),
        "chr_f1_tuned": cls(m_tuned, "CHR", "f1"),
        "hc_precision_tuned": cls(m_tuned, "HC", "precision"),
        "hc_recall_tuned": cls(m_tuned, "HC", "recall"),
        "hc_f1_tuned": cls(m_tuned, "HC", "f1"),
        "n_train": str(n_train),
        "n_test": str(n_test),
    }


def update_summary_csv(csv_path: str, row: dict) -> None:
    """
    Upsert one run's row into the per-model summary CSV, keyed by
    (methodology, max_length, seed), so the file fills up row-by-row across
    individual runs and ends complete after a run-everything sweep. Rows keep
    METHOD_ORDER ordering (then max_length, then seed) regardless of the order
    the runs happened in.
    """
    def key(r: dict):
        return (r["methodology"], r.get("max_length", ""), r.get("seed", ""))

    rows = {}
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for existing in csv.DictReader(f):
                rows[key(existing)] = existing
    rows[key(row)] = row

    def order(k):
        name, max_length, seed = k
        try:
            m = (0, METHOD_ORDER.index(name))
        except ValueError:
            m = (1, name)
        def num(s):
            return int(s) if str(s).isdigit() else -1
        return (m, num(max_length), num(seed))

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for k in sorted(rows, key=order):
            # tolerate rows written by an older schema
            writer.writerow({fld: rows[k].get(fld, "") for fld in SUMMARY_FIELDS})


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)}")


def save_results(
    out_dir: str,
    *,
    model_name: str,
    config: dict,
    history: dict,
    m_default: dict,
    m_tuned: dict,
    n_train: int,
    n_test: int,
    criterion: str,
) -> None:
    """
    Write the standardized artifacts for one model into ``out_dir``:
      results.json      -- config + per-epoch history + both metric sets
      results.txt       -- the human-readable report
      loss_curve.png    -- train/test loss vs epoch
      accuracy_curve.png-- train/test accuracy vs epoch
      metrics_bar.png   -- final test performance bars

    Also upserts this run's (methodology, max_length, seed) row into the
    per-model summary CSV (results/<model>/summary.csv), so single runs fill
    it incrementally and a full sweep fills every row.

    ``config`` must contain only model id / hyperparameters / class counts —
    never the transcript path or filenames — so nothing sensitive is written to
    a committable file.
    """
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "model": model_name,
        "config": config,
        "n_train": n_train,
        "n_test": n_test,
        "threshold_criterion": criterion,
        "history": history,
        "metrics": {"default": m_default, "tuned": m_tuned},
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)

    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(format_report(m_default, m_tuned, n_test, criterion) + "\n")

    plot_loss(history, os.path.join(out_dir, "loss_curve.png"))
    plot_accuracy(history, os.path.join(out_dir, "accuracy_curve.png"))
    plot_metrics_bar(m_default, m_tuned, os.path.join(out_dir, "metrics_bar.png"))

    # out_dir is results/<model>/<methodology>/len<λ>_seed<σ>; the per-model
    # summary sits at results/<model>/summary.csv, two levels up
    summary_path = os.path.join(os.path.dirname(os.path.dirname(out_dir)), "summary.csv")
    update_summary_csv(
        summary_path,
        _summary_row(model_name, config, m_default, m_tuned, n_train, n_test, criterion),
    )

    print(f"saved results to {out_dir}/")
    print(f"updated summary at {summary_path}")
