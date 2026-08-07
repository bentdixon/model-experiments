"""
CHR vs. HC classifier: mean-pooled transcript embeddings + a small FFN head.

This is classifier_mean_pool.py's featurization (one masked-mean vector per
patient over the whole concatenated transcript) with classifier_attention_pool_
ffn.py's head (Linear -> GELU -> Dropout -> Linear) instead of a bare linear
probe. It isolates one question: on the *dense* mean-pool representation -- the
top methodology on raw Gemma-4 -- does a bit of nonlinear mixing add anything a
linear boundary can't already capture? The FFN is the SAME size as the one in
the attention-pool FFN head (MLP_HIDDEN / DROPOUT below), so "mean_pool ->
linear" vs "mean_pool -> FFN" vs "attention -> FFN" are directly comparable.

Because the featurization is identical to mean_pool's, this script SHARES the
mean-pool transcript cache (kind="transcript", identical cache_config) -- only
the head differs, so no re-extraction is needed (run mean_pool first, or just
reuse its existing cache).

Pipeline:
  1. Concatenate each patient's participant utterances into one string.
  2. Frozen backbone -> masked mean-pool -> one (d,) vector per patient.
  3. Load from the shared mean-pool cache (rebuild only if config/source change).
  4. Stratified 80/20 split.
  5. Train FFNHead(d -> mlp_hidden -> 1) (per-patient grad accumulation,
     class-weighted BCE); dropout is train/eval-toggled by the shared loop.
  6. Tune the threshold on TRAIN, then report test metrics and write results to
     results/<model>/mean_pool_ffn/.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import numpy as np
import torch
import torch.nn as nn
from labl.transcripts import Transcript
from typing import Tuple
from dotenv import load_dotenv

from shared.utils import (
    set_seed,
    dir_fingerprint,
    HFEmbedder,
    parse_runtime_args,
    embedding_cache_dir,
    load_dense_cache,
    save_dense_cache,
    stratified_split,
    take,
    train_head,
    predict_probs,
    select_threshold,
    compute_metrics,
    format_report,
    results_dir,
    save_results,
)

load_dotenv()

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
GPU = 0
MODEL_ID = "google/gemma-4-E2B"
LOAD_MODE = "bf16"         # bf16 | 8bit | 4bit (quantize large backbones to fit)
MAX_LENGTH = 8192          # truncate long transcripts to avoid OOM
EXTRACT_BATCH = 8          # transcripts per forward pass during extraction
MLP_HIDDEN = 128           # width of the hidden layer before the logit (matches attention FFN)
DROPOUT = 0.3              # dropout on the hidden layer (matches attention FFN)
ACCUM_STEPS = 8            # patients accumulated per optimizer step (sim. batch size)
LR = 1e-3
EPOCHS = 100
TEST_SIZE = 0.20
PATIENCE = 5               # early-stop after this many epochs without train-loss improvement (0 = off)
SEED = 42
SESSION = "session001"     # only use baseline-session transcripts (one per patient)
LANGUAGE = None            # optional language filter (e.g. "en"); None = all languages

# Threshold tuning: how to pick the CHR/HC decision cutoff from TRAIN probs.
#   "f1"               -> maximize CHR F1 (balanced precision/recall on CHR)
#   "youden"           -> maximize TPR - FPR (ROC operating point, cost-neutral)
#   "chr_recall_floor" -> maximize CHR recall s.t. HC recall >= HC_RECALL_FLOOR
THRESHOLD_CRITERION = "youden"
HC_RECALL_FLOOR = 0.50     # only used when criterion == "chr_recall_floor"

TRANSCRIPT_DIR = os.environ.get("TRANSCRIPT_DIR")
if not TRANSCRIPT_DIR:
    raise RuntimeError(
        "TRANSCRIPT_DIR is not set. Copy .env.example to .env and set it "
        "to the absolute path of the sorted transcripts directory."
    )
# SHARES the mean-pool transcript cache: same kind ("transcript") and identical
# cache_config as classifier_mean_pool.py, since the embeddings are the same and
# only the head differs. Anchored to the repo, not the CWD.
CACHE_DIR = embedding_cache_dir(MODEL_ID, "transcript", MAX_LENGTH, LANGUAGE)


# ----------------------------------------------------------------------
# Cache (one dense (N, d) tensor for the whole cohort) -- shared with mean_pool
# ----------------------------------------------------------------------
def cache_config() -> dict:
    return {"model_id": MODEL_ID, "load_mode": LOAD_MODE, "max_length": MAX_LENGTH,
            "pooling": "masked_mean_transcript", "session": SESSION, "language": LANGUAGE}


def build_cache(device: str) -> Tuple[torch.Tensor, np.ndarray]:
    fingerprint = dir_fingerprint(TRANSCRIPT_DIR)

    cached = load_dense_cache(CACHE_DIR, cache_config(), fingerprint)
    if cached is not None:
        print("valid cache found, loading from disk")
        return cached

    print("cache missing or stale (config or source dir changed), rebuilding")
    Transcript.set_directory_path(TRANSCRIPT_DIR)
    texts, labels = [], []
    for t in Transcript.list_transcripts():
        # guard against non-baseline sessions
        if t.session != SESSION:
            continue
        if LANGUAGE and t.language.name != LANGUAGE:
            continue
        utterances = [line.text for line in t.participant_lines if line.text.strip()]
        if not utterances:
            continue
        texts.append(" ".join(utterances))
        labels.append(1 if t.group_status.name == "CHR" else 0)

    y = np.array(labels, dtype=np.float32)
    print(f"loaded {len(texts)} transcripts  "
          f"(CHR={int(y.sum())}, HC={int((y == 0).sum())})")

    print("extracting embeddings (one-time cost)...")
    embedder = HFEmbedder(MODEL_ID, device, MAX_LENGTH, load_mode=LOAD_MODE)
    X = embedder.embed(texts, EXTRACT_BATCH)  # (N, d) on CPU

    save_dense_cache(CACHE_DIR, cache_config(), fingerprint, X, y)

    del embedder
    torch.cuda.empty_cache()
    return X, y


# ----------------------------------------------------------------------
# Classifier head: 1-hidden-layer FFN (same shape as AttentionPoolFFNHead's head)
# ----------------------------------------------------------------------
class FFNHead(nn.Module):
    """
    Linear(d -> mlp_hidden) -> GELU -> Dropout -> Linear(mlp_hidden -> 1) over one
    patient's pooled embedding. Same head as classifier_attention_pool_ffn.py,
    minus the attention pool (the transcript is already pooled to a single vector).
    """

    def __init__(self, hidden_size: int, mlp_hidden: int, dropout: float):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (d,) one patient -> (1,) logit
        return self.head(x)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    global MODEL_ID, LOAD_MODE, EXTRACT_BATCH, GPU, MAX_LENGTH, SEED, LANGUAGE, PATIENCE, CACHE_DIR
    args = parse_runtime_args(MODEL_ID, EXTRACT_BATCH, GPU, MAX_LENGTH, SEED, PATIENCE)
    MODEL_ID, LOAD_MODE, EXTRACT_BATCH, GPU, MAX_LENGTH, SEED, PATIENCE = (
        args.model, args.load_mode, args.extract_batch, args.gpu,
        args.max_length, args.seed, args.patience,
    )
    LANGUAGE = args.language
    # model / max_length may have changed via CLI, so recompute the cache dir
    CACHE_DIR = embedding_cache_dir(MODEL_ID, "transcript", MAX_LENGTH, LANGUAGE)

    set_seed(SEED)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    X, y = build_cache(device)
    n_chr, n_hc = int(y.sum()), int((y == 0).sum())
    print(f"{X.shape[0]} patients  (CHR={n_chr}, HC={n_hc})  d={X.shape[1]}")

    train_idx, test_idx = stratified_split(y, TEST_SIZE, SEED)
    X_train, X_test = take(X, train_idx), take(X, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"train={len(train_idx)}  test={len(test_idx)}")

    head = FFNHead(X.shape[1], MLP_HIDDEN, DROPOUT)
    history = train_head(
        head, X_train, y_train, X_test, y_test, device,
        epochs=EPOCHS, lr=LR, accum_steps=ACCUM_STEPS, patience=PATIENCE,
    )

    # derive threshold on TRAIN probs only, then freeze for test
    train_probs = predict_probs(head, X_train, device)
    tuned_t = select_threshold(train_probs, y_train, THRESHOLD_CRITERION, HC_RECALL_FLOOR)

    test_probs = predict_probs(head, X_test, device)
    m_default = compute_metrics(test_probs, y_test, 0.5)
    m_tuned = compute_metrics(test_probs, y_test, tuned_t)

    print("\n" + format_report(m_default, m_tuned, len(test_idx), THRESHOLD_CRITERION))

    config = {
        "model_id": MODEL_ID,
        "load_mode": LOAD_MODE,
        "max_length": MAX_LENGTH,
        "pooling": "masked_mean_transcript",
        "session": SESSION,
        "mlp_hidden": MLP_HIDDEN,
        "dropout": DROPOUT,
        "lr": LR,
        "epochs": EPOCHS,
        "accum_steps": ACCUM_STEPS,
        "test_size": TEST_SIZE,
        "seed": SEED,
        "patience": PATIENCE,
        "n_chr": n_chr,
        "n_hc": n_hc,
    }
    save_results(
        results_dir(MODEL_ID, "mean_pool_ffn", MAX_LENGTH, SEED, LANGUAGE),
        model_name="mean_pool_ffn", config=config,
        history=history, m_default=m_default, m_tuned=m_tuned,
        n_train=len(train_idx), n_test=len(test_idx), criterion=THRESHOLD_CRITERION,
    )


if __name__ == "__main__":
    main()
