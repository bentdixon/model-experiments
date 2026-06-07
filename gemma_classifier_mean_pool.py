"""
CHR vs. HC linear probe on a frozen Gemma base model (mean-pool baseline).

This is the SIMPLE baseline: one vector per patient via masked mean-pooling
over the whole concatenated transcript. It mirrors the evaluation and caching
strategy of the per-utterance attention-pool model so the two are directly
comparable.

Pipeline:
  1. Concatenate each patient's participant utterances into one string.
  2. Run the FROZEN base model (no chat template) over raw text.
  3. Masked mean-pool the last hidden state -> one (d,) vector per patient.
  4. Cache embeddings to disk (invalidated if model/config/source dir change).
  5. Stratified shuffled 80/20 split.
  6. Train Linear(d -> 1) head with BCEWithLogitsLoss.
  7. Report accuracy, AUROC, dual-class AUPRC (CHR + HC, each vs baseline),
     and per-class precision/recall/F1.

Notes:
  - AutoModel / AutoTokenizer (base model), not the causal-LM / processor
    variants. Raw representations, no generation, no chat template.
  - Embeddings extracted ONCE under no_grad; the backbone never trains.
  - Pooled embeddings are a clean (N, d) tensor, so training uses real
    DataLoader mini-batching. ACCUM_STEPS gives an effective batch size
    comparable to the attention-pool model for a fair architecture comparison.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import json
import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
)
from labl.transcripts import Transcript
from typing import List, Tuple

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
GPU = 0
MODEL_ID = "google/gemma-4-E2B"
MAX_LENGTH = 8192          # truncate long transcripts to avoid OOM
EXTRACT_BATCH = 8          # transcripts per forward pass during extraction
TRAIN_BATCH = 16           # embeddings per micro-batch
ACCUM_STEPS = 1            # micro-batches per optimizer step (effective batch
                           # = TRAIN_BATCH * ACCUM_STEPS); 16x1 here matches the
                           # attention-pool model's 16-patient effective batch
LR = 1e-3
EPOCHS = 60
TEST_SIZE = 0.20
SEED = 42

# Threshold tuning: how to pick the CHR/HC decision cutoff from TRAIN probs.
#   "f1"               -> maximize CHR F1 (balanced precision/recall on CHR)
#   "youden"           -> maximize TPR - FPR (ROC operating point, cost-neutral)
#   "chr_recall_floor" -> maximize CHR recall s.t. HC recall >= HC_RECALL_FLOOR
THRESHOLD_CRITERION = "f1"
HC_RECALL_FLOOR = 0.50     # only used when criterion == "chr_recall_floor"

TRANSCRIPT_DIR = (
    "/data/data/wolfflab/Data/AMPSCZ_NDA_release_4/sorted_transcripts/open"
)
CACHE_DIR = "./meanpool_embeddings_cache"


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Embedding extraction (frozen backbone, run once)
# ----------------------------------------------------------------------
class GemmaEmbedder:
    """
    Frozen Gemma base model. Turns raw text into one vector per input via
    masked mean-pooling over the last hidden state.

    masked mean-pooling: average per-token hidden vectors over real tokens
    only. The attention mask is 1 for real tokens, 0 for padding; multiply,
    sum, divide by the mask sum -> mean over content, padding ignored.
    """

    def __init__(self, model_id: str, device: str):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, dtype="auto").to(device)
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
            max_length=MAX_LENGTH,
        ).to(self.device)

        out = self.model(**enc)
        last = out.last_hidden_state                              # (B, seq, d)
        mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype) # (B, seq, 1)
        summed = (last * mask).sum(dim=1)                         # (B, d)
        counts = mask.sum(dim=1).clamp(min=1)                     # (B, 1)
        return (summed / counts).float().cpu()

    def embed_all(self, texts: List[str], batch_size: int) -> torch.Tensor:
        """
        Length-sorted batching keeps padding (and GPU memory) roughly flat,
        then restores original order. Returns (N, d) on CPU.
        """
        n = len(texts)
        lengths = [
            len(self.tokenizer(t, truncation=True, max_length=MAX_LENGTH)["input_ids"])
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
            print(f"  embedded {min(i + batch_size, n)}/{n}")
        emb = torch.cat(chunks, dim=0)
        return emb[inv].contiguous()


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------
def cache_config() -> dict:
    return {"model_id": MODEL_ID, "max_length": MAX_LENGTH, "pooling": "masked_mean_transcript"}


def dir_fingerprint() -> str:
    """
    Hash of the transcript source: directory path plus a sorted listing of
    (relative filename, size) for every file under it. Changes if the path
    changes or files are added/removed/renamed/resized. Does NOT detect an
    edit that leaves a filename and byte-size unchanged.
    """
    entries = [TRANSCRIPT_DIR]
    for root, _, files in os.walk(TRANSCRIPT_DIR):
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, TRANSCRIPT_DIR)
            entries.append(f"{rel}:{os.path.getsize(full)}")
    blob = "\n".join(sorted(entries)).encode()
    return hashlib.sha256(blob).hexdigest()


def manifest_path() -> str:
    return os.path.join(CACHE_DIR, "manifest.json")


def data_path() -> str:
    return os.path.join(CACHE_DIR, "embeddings.pt")


def cache_is_valid(fingerprint: str) -> bool:
    mp = manifest_path()
    if not (os.path.exists(mp) and os.path.exists(data_path())):
        return False
    with open(mp) as f:
        m = json.load(f)
    return m.get("config") == cache_config() and m.get("dir_fingerprint") == fingerprint


def build_cache(device: str) -> Tuple[torch.Tensor, np.ndarray]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    fingerprint = dir_fingerprint()

    if cache_is_valid(fingerprint):
        print("valid cache found, loading from disk")
        rec = torch.load(data_path())
        return rec["X"], rec["y"].numpy()

    print("cache missing or stale (config or source dir changed), rebuilding")
    Transcript.set_directory_path(TRANSCRIPT_DIR)
    texts, labels = [], []
    for t in Transcript.list_transcripts():
        utterances = [line.text for line in t.participant_lines if line.text.strip()]
        if not utterances:
            continue
        texts.append(" ".join(utterances))
        labels.append(1 if t.group_status.name == "CHR" else 0)

    y = np.array(labels, dtype=np.float32)
    print(f"loaded {len(texts)} transcripts  "
          f"(CHR={int(y.sum())}, HC={int((y == 0).sum())})")

    print("extracting embeddings (one-time cost)...")
    embedder = GemmaEmbedder(MODEL_ID, device)
    X = embedder.embed_all(texts, EXTRACT_BATCH)  # (N, d) on CPU

    torch.save(
        {"X": X.clone(), "y": torch.from_numpy(y)},  # clone: drop shared storage
        data_path(),
    )
    with open(manifest_path(), "w") as f:
        json.dump(
            {"config": cache_config(), "n_patients": len(texts), "dir_fingerprint": fingerprint},
            f,
            indent=2,
        )

    del embedder
    torch.cuda.empty_cache()
    return X, y


# ----------------------------------------------------------------------
# Classifier head
# ----------------------------------------------------------------------
class LinearHead(nn.Module):
    """Single linear layer mapping a pooled embedding to one logit."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)  # (B, 1)


# ----------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------
def train_head(
    head: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    device: str,
) -> None:
    head.to(device)
    ds = TensorDataset(X_train, y_train)
    loader = DataLoader(ds, batch_size=TRAIN_BATCH, shuffle=True)
    optim = torch.optim.AdamW(head.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    head.train()
    for epoch in range(EPOCHS):
        total = 0.0
        optim.zero_grad()
        for step, (xb, yb) in enumerate(loader):
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            logits = head(xb)
            # divide by ACCUM_STEPS so accumulated grads average over the
            # simulated batch, keeping effective LR independent of it
            loss = loss_fn(logits, yb) / ACCUM_STEPS
            loss.backward()
            total += loss.item() * ACCUM_STEPS           # undo scaling for logging

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(loader):
                optim.step()
                optim.zero_grad()
        print(f"epoch {epoch + 1:02d}/{EPOCHS}  loss={total / len(loader):.4f}")


def select_threshold(
    probs: np.ndarray,
    y: np.ndarray,
    criterion: str,
    hc_recall_floor: float = 0.50,
) -> float:
    """
    Derive a decision threshold from probabilities and labels. Call this on
    the TRAIN set only, then freeze the returned value for test evaluation.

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
        pred_chr = probs >= t
        return (pred_chr & chr_true).sum() / max(chr_true.sum(), 1)

    def hc_recall(t):
        pred_hc = probs < t
        return (pred_hc & hc_true).sum() / max(hc_true.sum(), 1)

    if criterion == "f1":
        from sklearn.metrics import f1_score
        scores = [f1_score(y, (probs >= t).astype(int), zero_division=0) for t in candidates]
        return float(candidates[int(np.argmax(scores))])

    if criterion == "youden":
        scores = [chr_recall(t) + hc_recall(t) - 1.0 for t in candidates]
        return float(candidates[int(np.argmax(scores))])

    if criterion == "chr_recall_floor":
        meeting = [t for t in candidates if hc_recall(t) >= hc_recall_floor]
        if meeting:
            # lowest t meeting the floor = most CHR caught while holding HC recall
            return float(min(meeting))
        # no threshold meets the floor: pick the one with best HC recall
        return float(candidates[int(np.argmax([hc_recall(t) for t in candidates]))])

    raise ValueError(f"unknown THRESHOLD_CRITERION: {criterion}")


@torch.no_grad()
def predict_probs(head: nn.Module, X: torch.Tensor, device: str) -> np.ndarray:
    head.eval()
    logits = head(X.to(device)).squeeze(1).cpu()
    return torch.sigmoid(logits).numpy()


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
    y = y.astype(int)
    preds = (probs >= threshold).astype(int)

    auprc_chr = average_precision_score((y == 1).astype(int), probs)
    auprc_hc = average_precision_score((y == 0).astype(int), 1.0 - probs)

    prec, rec, f1, support = precision_recall_fscore_support(
        y, preds, labels=[0, 1], zero_division=0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, preds),
        "auroc": roc_auc_score(y, probs),
        "auprc": {
            "CHR": {"score": auprc_chr, "baseline": (y == 1).mean()},
            "HC": {"score": auprc_hc, "baseline": (y == 0).mean()},
        },
        "per_class": {
            "HC": {"precision": prec[0], "recall": rec[0], "f1": f1[0], "n": int(support[0])},
            "CHR": {"precision": prec[1], "recall": rec[1], "f1": f1[1], "n": int(support[1])},
        },
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    set_seed(SEED)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    X, y = build_cache(device)
    y_t = torch.from_numpy(y)
    print(f"{X.shape[0]} patients  (CHR={int(y.sum())}, HC={int((y == 0).sum())})  d={X.shape[1]}")

    # stratified + shuffled 80/20 split
    idx = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, shuffle=True, random_state=SEED
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_t[train_idx], y_t[test_idx]
    print(f"train={len(train_idx)}  test={len(test_idx)}")

    head = LinearHead(X.shape[1])
    train_head(head, X_train, y_train, device)

    # derive threshold on TRAIN probs only, then freeze for test
    train_probs = predict_probs(head, X_train, device)
    tuned_t = select_threshold(
        train_probs, y_train.numpy(), THRESHOLD_CRITERION, HC_RECALL_FLOOR
    )

    test_probs = predict_probs(head, X_test, device)
    y_test_np = y_test.numpy()
    m_default = compute_metrics(test_probs, y_test_np, 0.5)
    m_tuned = compute_metrics(test_probs, y_test_np, tuned_t)

    report(m_default, m_tuned, len(test_idx), THRESHOLD_CRITERION)


def report(m_default: dict, m_tuned: dict, n: int, criterion: str) -> None:
    # threshold-free metrics are identical across thresholds; print once
    print("\n" + "=" * 56)
    print(f"TEST METRICS  (n={n})")
    print("=" * 56)
    print(f"AUROC      {m_default['auroc']:.3f}   (threshold-free)")
    for cls in ("CHR", "HC"):
        a = m_default["auprc"][cls]
        note = "(clinical target)" if cls == "CHR" else "(honesty check)"
        print(f"AUPRC {cls:>3}  {a['score']:.3f}   [baseline {a['baseline']:.3f}]  {note}")
    print("-" * 56)

    for tag, m in (("threshold = 0.500 (default)", m_default),
                   (f"threshold = {m_tuned['threshold']:.3f} (tuned: {criterion})", m_tuned)):
        print(tag)
        print(f"  accuracy {m['accuracy']:.3f}")
        for cls in ("CHR", "HC"):
            c = m["per_class"][cls]
            print(f"  {cls:>3}  P={c['precision']:.3f}  R={c['recall']:.3f}  "
                  f"F1={c['f1']:.3f}  (n={c['n']})")
        print("-" * 56)
    print("=" * 56)


if __name__ == "__main__":
    main()