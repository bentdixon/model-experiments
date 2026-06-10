"""
CHR vs. HC classifier using per-utterance Gemma embeddings + multi-head
attention pooling, with a small FFN before the final logit.

Identical to gemma_classifier_attention_pool_multihead.py except the head
inserts one hidden layer (Linear -> GELU -> Dropout -> Linear) between the
concatenated multi-head pooled vector and the logit, to test whether a bit of
nonlinear mixing of the pooled representation helps. Split, training, threshold
tuning, metrics, reporting and saved artifacts are shared with the other
classifiers (see shared/utils.py) so the variants are directly comparable. The
embedding cache is shared with the linear attention models (identical
cache_config), so no re-extraction is needed.

Pipeline:
  1. For each patient, embed EACH participant utterance separately with a
     frozen Gemma base model (masked mean-pool over the utterance's tokens).
     -> a patient is a set of utterance vectors, H in R^(n_i x d).
  2. Cache these to disk (one file per patient). On rerun, load from cache
     if the config matches; otherwise re-extract.
  3. MultiHeadAttentionPoolFFNHead learns NUM_HEADS independent weighted
     averages over each patient's utterance vectors, concatenates them, then a
     1-hidden-layer FFN predicts CHR (1) vs HC (0).
  4. Stratified shuffled 80/20 split. Per-patient grad-accumulation training
     (class-weighted BCE), monitoring train/test loss and accuracy each epoch.
  5. Tune the decision threshold on TRAIN, then report test metrics and write
     results to results/attention_pool_multihead_ffn/.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from labl.transcripts import Transcript
from typing import List, Tuple
from dotenv import load_dotenv

from shared.utils import (
    set_seed,
    dir_fingerprint,
    HFEmbedder,
    parse_runtime_args,
    stratified_split,
    take,
    train_head,
    predict_probs,
    select_threshold,
    compute_metrics,
    format_report,
    save_results,
)

load_dotenv()

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
GPU = 1
MODEL_ID = "google/gemma-4-E2B"
LOAD_MODE = "bf16"         # bf16 | 8bit | 4bit (quantize large backbones to fit)
MAX_LENGTH = 512            # per UTTERANCE now, not whole transcript
EXTRACT_BATCH = 32          # utterances per forward pass during extraction
NUM_HEADS = 4               # independent attention queries
MLP_HIDDEN = 128           # width of the hidden layer before the logit
DROPOUT = 0.3              # dropout on the hidden layer
LR = 1e-3
EPOCHS = 30
ACCUM_STEPS = 16           # patients accumulated per optimizer step (sim. batch size)
TEST_SIZE = 0.20
SEED = 42

# Threshold tuning: how to pick the CHR/HC decision cutoff from TRAIN probs.
#   "f1"               -> maximize CHR F1 (balanced precision/recall on CHR)
#   "youden"           -> maximize TPR - FPR (ROC operating point, cost-neutral)
#   "chr_recall_floor" -> maximize CHR recall s.t. HC recall >= HC_RECALL_FLOOR
THRESHOLD_CRITERION = "f1"
HC_RECALL_FLOOR = 0.50     # only used when criterion == "chr_recall_floor"

TRANSCRIPT_DIR = os.environ.get("TRANSCRIPT_DIR")
if not TRANSCRIPT_DIR:
    raise RuntimeError(
        "TRANSCRIPT_DIR is not set. Copy .env.example to .env and set it "
        "to the absolute path of the sorted transcripts directory."
    )

CACHE_DIR = "./utterance_embeddings_cache"


# ----------------------------------------------------------------------
# Cache (one ragged (n_i, d) tensor per patient)
# ----------------------------------------------------------------------
def cache_config() -> dict:
    return {"model_id": MODEL_ID, "load_mode": LOAD_MODE, "max_length": MAX_LENGTH,
            "pooling": "masked_mean"}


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
    fingerprint = dir_fingerprint(TRANSCRIPT_DIR)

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
    embedder = HFEmbedder(MODEL_ID, device, MAX_LENGTH, load_mode=LOAD_MODE)
    H_list, labels = [], []
    for i, (utterances, label) in enumerate(patients):
        H = embedder.embed(utterances, EXTRACT_BATCH)     # (n_i, d)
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
# Multi-head attention-pooling classifier head with a small FFN
# ----------------------------------------------------------------------
class MultiHeadAttentionPoolFFNHead(nn.Module):
    """
    NUM_HEADS independent learned weighted averages over a patient's utterance
    embeddings. Each head has its own query vector and produces its own patient
    vector; the heads are concatenated and fed to a 1-hidden-layer FFN
    classifier. Backbone stays frozen; only this trains.

    queries Q:  (num_heads, d) -- one learned scoring vector per head.
    scores:     per head, dot of each utterance with that head's query.
    weights a:  per head, softmax over utterances (each head's weights sum to 1).
    z_h:        per head, weighted sum of utterance vectors (a patient vector).
    z:          concatenation of all z_h -> (num_heads * d,).
    head:       Linear(num_heads*d -> mlp_hidden) -> GELU -> Dropout
                -> Linear(mlp_hidden -> 1).

    Why multi-head: a single query learns one notion of "what matters". Multiple
    queries let different heads attend to different signals (e.g. one head on
    disfluent utterances, another on referentially sparse ones). The FFN then
    models nonlinear combinations of those heads' vectors rather than a single
    linear boundary. More capacity, so more overfitting risk on the minority
    class -- watch HC metrics.
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_hidden: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.queries = nn.Parameter(
            torch.randn(num_heads, hidden_size) / hidden_size**0.5
        )
        self.head = nn.Sequential(
            nn.Linear(num_heads * hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        H: (n, d) utterance embeddings for ONE patient.
        returns: (1,) logit
        """
        scores = (H @ self.queries.T) / self.hidden_size**0.5  # (n, num_heads)
        weights = F.softmax(scores, dim=0)                     # (n, num_heads), each col sums to 1
        z = weights.T @ H                                      # (num_heads, d)
        z = z.reshape(-1)                                      # (num_heads * d,)
        return self.head(z)                                    # (1,)

    @torch.no_grad()
    def attention_weights(self, H: torch.Tensor) -> torch.Tensor:
        """
        Per-head utterance weights for interpretability.
        Returns: (n, num_heads) -- column h is head h's distribution over utterances.
        """
        scores = (H @ self.queries.T) / self.hidden_size**0.5
        return F.softmax(scores, dim=0)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    global MODEL_ID, LOAD_MODE, EXTRACT_BATCH, GPU
    args = parse_runtime_args(MODEL_ID, EXTRACT_BATCH, GPU)
    MODEL_ID, LOAD_MODE, EXTRACT_BATCH, GPU = (
        args.model, args.load_mode, args.extract_batch, args.gpu
    )

    set_seed(SEED)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    H_list, y = build_cache(device)
    d = H_list[0].shape[1]
    n_chr, n_hc = int(y.sum()), int((y == 0).sum())
    print(f"{len(H_list)} patients  (CHR={n_chr}, HC={n_hc})  d={d}")

    train_idx, test_idx = stratified_split(y, TEST_SIZE, SEED)
    H_train, H_test = take(H_list, train_idx), take(H_list, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"train={len(train_idx)}  test={len(test_idx)}  heads={NUM_HEADS}")

    head = MultiHeadAttentionPoolFFNHead(d, NUM_HEADS, MLP_HIDDEN, DROPOUT)
    history = train_head(
        head, H_train, y_train, H_test, y_test, device,
        epochs=EPOCHS, lr=LR, accum_steps=ACCUM_STEPS,
    )

    # derive threshold on TRAIN probs only, then freeze for test
    train_probs = predict_probs(head, H_train, device)
    tuned_t = select_threshold(train_probs, y_train, THRESHOLD_CRITERION, HC_RECALL_FLOOR)

    test_probs = predict_probs(head, H_test, device)
    m_default = compute_metrics(test_probs, y_test, 0.5)
    m_tuned = compute_metrics(test_probs, y_test, tuned_t)

    print("\n" + format_report(m_default, m_tuned, len(test_idx), THRESHOLD_CRITERION))

    config = {
        "model_id": MODEL_ID,
        "load_mode": LOAD_MODE,
        "max_length": MAX_LENGTH,
        "pooling": "attention_multihead_ffn",
        "num_heads": NUM_HEADS,
        "mlp_hidden": MLP_HIDDEN,
        "dropout": DROPOUT,
        "lr": LR,
        "epochs": EPOCHS,
        "accum_steps": ACCUM_STEPS,
        "test_size": TEST_SIZE,
        "seed": SEED,
        "n_chr": n_chr,
        "n_hc": n_hc,
    }
    save_results(
        "results/attention_pool_multihead_ffn", model_name="attention_pool_multihead_ffn",
        config=config, history=history, m_default=m_default, m_tuned=m_tuned,
        n_train=len(train_idx), n_test=len(test_idx), criterion=THRESHOLD_CRITERION,
    )


if __name__ == "__main__":
    main()
