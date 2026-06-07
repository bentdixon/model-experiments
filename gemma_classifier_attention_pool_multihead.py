"""
CHR vs. HC classifier using per-utterance Gemma embeddings + multi-head
attention pooling.

Pipeline:
  1. For each patient, embed EACH participant utterance separately with a
     frozen Gemma base model (masked mean-pool over the utterance's tokens).
     -> a patient is a set of utterance vectors, H in R^(n_i x d).
  2. Cache these to disk (one file per patient). On rerun, load from cache
     if the config matches; otherwise re-extract.
  3. MultiHeadAttentionPoolHead learns NUM_HEADS independent weighted averages
     over each patient's utterance vectors, concatenates them, then a linear
     classifier predicts CHR (1) vs HC (0).
  4. Stratified, shuffled 80/20 split. Loop-batched training (patients have
     different utterance counts, so they can't be stacked into one tensor).
     Class-weighted loss to counter CHR/HC imbalance.
     Report test AUROC + accuracy.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import json
import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
GPU = 1
MODEL_ID = "google/gemma-4-E2B"
MAX_LENGTH = 512            # per UTTERANCE now, not whole transcript
EXTRACT_BATCH = 32          # utterances per forward pass during extraction
NUM_HEADS = 4               # independent attention queries
LR = 1e-3
EPOCHS = 30
ACCUM_STEPS = 16           # patients accumulated per optimizer step (sim. batch size)
TEST_SIZE = 0.20
SEED = 42

TRANSCRIPT_DIR = (
    "/data/data/wolfflab/Data/AMPSCZ_NDA_release_4/sorted_transcripts/open"
)

CACHE_DIR = "./utterance_embeddings_cache"


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Embedding extraction (frozen backbone)
# ----------------------------------------------------------------------
class GemmaEmbedder:
    """
    Frozen Gemma base model. Turns a list of utterance strings into one
    vector each via masked mean-pooling over each utterance's tokens.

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
    def embed_utterances(self, utterances: List[str]) -> torch.Tensor:
        """
        Embed one patient's utterances. Length-sorted internally to keep
        padding (and therefore memory) roughly flat across batches, then
        restored to original order.
        Returns: (n_utterances, hidden_size) float32 on CPU.
        """
        n = len(utterances)
        lengths = [
            len(self.tokenizer(u, truncation=True, max_length=MAX_LENGTH)["input_ids"])
            for u in utterances
        ]
        order = sorted(range(n), key=lambda i: lengths[i])
        inv = [0] * n
        for new_pos, old_idx in enumerate(order):
            inv[old_idx] = new_pos

        sorted_utts = [utterances[i] for i in order]
        chunks = []
        for i in range(0, n, EXTRACT_BATCH):
            chunks.append(self._embed_batch(sorted_utts[i : i + EXTRACT_BATCH]))
        emb = torch.cat(chunks, dim=0)
        return emb[inv].contiguous()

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


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------
def cache_config() -> dict:
    return {"model_id": MODEL_ID, "max_length": MAX_LENGTH, "pooling": "masked_mean"}


def dir_fingerprint() -> str:
    """
    Hash of the transcript source: the directory path plus a sorted listing
    of (relative filename, size) for every file under it. Changes if the
    directory path changes, or if files are added/removed/renamed/resized.
    Does NOT detect an edit that leaves a filename and byte-size unchanged.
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


def patient_path(idx: int) -> str:
    return os.path.join(CACHE_DIR, f"patient_{idx:05d}.pt")


def cache_is_valid(n_patients: int, fingerprint: str) -> bool:
    mp = manifest_path()
    if not os.path.exists(mp):
        return False
    with open(mp) as f:
        m = json.load(f)
    if (
        m.get("config") != cache_config()
        or m.get("n_patients") != n_patients
        or m.get("dir_fingerprint") != fingerprint
    ):
        return False
    return all(os.path.exists(patient_path(i)) for i in range(n_patients))


def load_cache(n_patients: int) -> Tuple[List[torch.Tensor], np.ndarray]:
    H_list, labels = [], []
    for i in range(n_patients):
        rec = torch.load(patient_path(i))
        H_list.append(rec["embeddings"])
        labels.append(rec["label"])
    return H_list, np.array(labels, dtype=np.float32)


def build_cache(device: str) -> Tuple[List[torch.Tensor], np.ndarray]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    fingerprint = dir_fingerprint()

    Transcript.set_directory_path(TRANSCRIPT_DIR)
    patients = []  # (utterances, label)
    for t in Transcript.list_transcripts():
        utterances = [line.text for line in t.participant_lines if line.text.strip()]
        if not utterances:
            continue
        label = 1 if t.group_status.name == "CHR" else 0
        patients.append((utterances, label))

    n_patients = len(patients)
    print(f"found {n_patients} non-empty transcripts")

    if cache_is_valid(n_patients, fingerprint):
        print("valid cache found, loading from disk")
        return load_cache(n_patients)

    # invalid or absent cache: wipe any stale patient files so a new source
    # directory never silently reuses old embeddings
    print("cache missing or stale (config or source dir changed), rebuilding")
    for fname in os.listdir(CACHE_DIR):
        if fname.startswith("patient_") and fname.endswith(".pt"):
            os.remove(os.path.join(CACHE_DIR, fname))

    print("extracting per-utterance embeddings (one-time cost)...")
    embedder = GemmaEmbedder(MODEL_ID, device)
    H_list, labels = [], []
    for i, (utterances, label) in enumerate(patients):
        H = embedder.embed_utterances(utterances)         # (n_i, d)
        torch.save(
            {"embeddings": H.clone(), "label": int(label)},  # clone: drop shared storage
            patient_path(i),
        )
        H_list.append(H)
        labels.append(label)
        print(f"  patient {i + 1}/{n_patients}  utterances={H.shape[0]}")

    with open(manifest_path(), "w") as f:
        json.dump(
            {
                "config": cache_config(),
                "n_patients": n_patients,
                "dir_fingerprint": fingerprint,
            },
            f,
            indent=2,
        )

    del embedder
    torch.cuda.empty_cache()
    return H_list, np.array(labels, dtype=np.float32)


# ----------------------------------------------------------------------
# Multi-head attention-pooling classifier head
# ----------------------------------------------------------------------
class MultiHeadAttentionPoolHead(nn.Module):
    """
    NUM_HEADS independent learned weighted averages over a patient's utterance
    embeddings. Each head has its own query vector and produces its own patient
    vector; the heads are concatenated and fed to a linear classifier. Backbone
    stays frozen; only this trains.

    queries Q:  (num_heads, d) -- one learned scoring vector per head.
    scores:     per head, dot of each utterance with that head's query.
    weights a:  per head, softmax over utterances (each head's weights sum to 1).
    z_h:        per head, weighted sum of utterance vectors (a patient vector).
    z:          concatenation of all z_h -> (num_heads * d,).
    logit:      linear(z) -> scalar.

    Why multi-head: a single query learns one notion of "what matters". Multiple
    queries let different heads attend to different signals (e.g. one head on
    disfluent utterances, another on referentially sparse ones). More capacity,
    so more overfitting risk on the minority class -- watch HC metrics.
    """

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.queries = nn.Parameter(
            torch.randn(num_heads, hidden_size) / hidden_size**0.5
        )
        self.fc = nn.Linear(num_heads * hidden_size, 1)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        H: (n, d) utterance embeddings for ONE patient.
        returns: (1,) logit
        """
        scores = (H @ self.queries.T) / self.hidden_size**0.5  # (n, num_heads)
        weights = F.softmax(scores, dim=0)                     # (n, num_heads), each col sums to 1
        z = weights.T @ H                                      # (num_heads, d)
        z = z.reshape(-1)                                      # (num_heads * d,)
        return self.fc(z)                                      # (1,)

    @torch.no_grad()
    def attention_weights(self, H: torch.Tensor) -> torch.Tensor:
        """
        Per-head utterance weights for interpretability.
        Returns: (n, num_heads) -- column h is head h's distribution over utterances.
        """
        scores = (H @ self.queries.T) / self.hidden_size**0.5
        return F.softmax(scores, dim=0)


# ----------------------------------------------------------------------
# Train / eval (loop-batched: one patient at a time per step)
# ----------------------------------------------------------------------
def train_head(
    head: nn.Module,
    H_train: List[torch.Tensor],
    y_train: np.ndarray,
    device: str,
) -> None:
    head.to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=LR)

    # pos_weight = (#HC / #CHR): up-weights the positive (CHR) term so the
    # majority class stops dominating. With CHR as the majority this is < 1,
    # which effectively up-weights HC errors relative to plain BCE.
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    pos_weight = torch.tensor([n_neg / n_pos], device=device, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    idx = list(range(len(H_train)))

    head.train()
    for epoch in range(EPOCHS):
        random.shuffle(idx)                               # shuffle each epoch
        total = 0.0
        optim.zero_grad()
        for step, i in enumerate(idx):
            H = H_train[i].to(device)
            y = torch.tensor([y_train[i]], device=device)
            logit = head(H)
            # divide by ACCUM_STEPS so accumulated grads average (not sum) over
            # the simulated batch, keeping the effective LR independent of it
            loss = loss_fn(logit, y) / ACCUM_STEPS
            loss.backward()
            total += loss.item() * ACCUM_STEPS            # undo scaling for logging

            # step every ACCUM_STEPS patients, and once more at the epoch end
            # to flush any remainder
            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(idx):
                optim.step()
                optim.zero_grad()
        print(f"epoch {epoch + 1:02d}/{EPOCHS}  loss={total / len(idx):.4f}")


@torch.no_grad()
def evaluate(
    head: nn.Module,
    H_test: List[torch.Tensor],
    y_test: np.ndarray,
) -> dict:
    """
    Returns a metrics dict. probs are P(label==1) = P(CHR).

    AUPRC is reported for BOTH classes, each against its own prevalence
    baseline:
      - CHR-AUPRC is the clinical target (detecting clinical high risk).
      - HC-AUPRC is the honesty check: HC is the minority here, so this is
        the number that collapses if the model just defaults to the CHR
        majority. A high CHR-AUPRC with a near-baseline HC-AUPRC means the
        model is mostly riding the class prior, not discriminating.
    """
    head.eval()
    device = head.queries.device
    probs = np.array([torch.sigmoid(head(H.to(device))).item() for H in H_test])
    preds = (probs >= 0.5).astype(int)
    y = y_test.astype(int)

    # CHR is class 1, scored by probs directly.
    # HC is class 0, scored by 1 - probs with relabeled ground truth.
    auprc_chr = average_precision_score((y == 1).astype(int), probs)
    auprc_hc = average_precision_score((y == 0).astype(int), 1.0 - probs)

    prec, rec, f1, support = precision_recall_fscore_support(
        y, preds, labels=[0, 1], zero_division=0
    )

    return {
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

    H_list, y = build_cache(device)
    d = H_list[0].shape[1]
    print(f"{len(H_list)} patients  (CHR={int(y.sum())}, HC={int((y == 0).sum())})  d={d}")

    # stratified + shuffled 80/20 split (shuffle=True is the default; stratify
    # keeps the CHR/HC ratio matched across train and test)
    idx = np.arange(len(H_list))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, shuffle=True, random_state=SEED
    )
    H_train = [H_list[i] for i in train_idx]
    H_test = [H_list[i] for i in test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"train={len(train_idx)}  test={len(test_idx)}  heads={NUM_HEADS}")

    head = MultiHeadAttentionPoolHead(d, NUM_HEADS)
    train_head(head, H_train, y_train, device)

    m = evaluate(head, H_test, y_test)

    print("\n" + "=" * 52)
    print(f"TEST METRICS  (n={len(test_idx)})")
    print("=" * 52)
    print(f"accuracy   {m['accuracy']:.3f}")
    print(f"AUROC      {m['auroc']:.3f}")
    print("-" * 52)
    for cls in ("CHR", "HC"):
        a = m["auprc"][cls]
        note = "  (clinical target)" if cls == "CHR" else "  (honesty check)"
        print(f"AUPRC {cls:>3}  {a['score']:.3f}   [baseline {a['baseline']:.3f}]{note}")
    print("-" * 52)
    for cls in ("CHR", "HC"):
        c = m["per_class"][cls]
        print(f"{cls:>3}  P={c['precision']:.3f}  R={c['recall']:.3f}  "
              f"F1={c['f1']:.3f}  (n={c['n']})")
    print("=" * 52)


if __name__ == "__main__":
    main()