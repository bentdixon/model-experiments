"""
CHR vs. HC probe on a frozen HF decoder, LAST-TOKEN pooled, with head DROPOUT.

Identical to classifier_last_token.py (see that file for the full list of
improvements distilled from Suganthan et al., arXiv:2503.02656), with one
addition: improvement #2, dropout on the head. The paper's tuned regularization
optimum is ~10% dropout on the attention-softmax / FFN outputs; for this linear
probe the analogous placement is dropout on the pooled feature vector before the
final linear. It costs nothing extra to extract - the last-token embeddings are
identical to classifier_last_token.py's, so this script SHARES that cache
(same model / pooling / max_length key) and only retrains the head.

Motivation: across the model-size sweep the plain heads were unstable at the
extremes (FFN heads collapsed to all-CHR at the smallest and largest backbones).
Dropout is the paper-sanctioned, zero-extraction-cost lever against exactly that
overfit-to-majority failure mode.

Pipeline is otherwise the mean_pool/last_token pipeline; results are written to
results/<model>/last_token_dropout/.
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
LOAD_MODE = "bf16"
MAX_LENGTH = 8192
EXTRACT_BATCH = 8
ACCUM_STEPS = 8
LR = 1e-3
EPOCHS = 100
TEST_SIZE = 0.20
PATIENCE = 5               # early-stop after this many epochs without train-loss improvement (0 = off)
SEED = 42
SESSION = "session001"
LANGUAGE = None            # optional language filter (e.g. "en"); None = all languages
POOLING = "last"           # last real token of the transcript (shares last_token cache)
DROPOUT = 0.1              # paper's tuned optimum

THRESHOLD_CRITERION = "youden"
HC_RECALL_FLOOR = 0.50

TRANSCRIPT_DIR = os.environ.get("TRANSCRIPT_DIR")
if not TRANSCRIPT_DIR:
    raise RuntimeError(
        "TRANSCRIPT_DIR is not set. Copy .env.example to .env and set it "
        "to the absolute path of the sorted transcripts directory."
    )
# Same key as classifier_last_token.py -> the two share one last-token cache.
CACHE_DIR = embedding_cache_dir(MODEL_ID, "transcript_lasttoken", MAX_LENGTH, LANGUAGE)


# ----------------------------------------------------------------------
# Cache (one dense (N, d) tensor for the whole cohort)
# ----------------------------------------------------------------------
def cache_config() -> dict:
    # must match classifier_last_token.py exactly so the cache is shared
    return {"model_id": MODEL_ID, "load_mode": LOAD_MODE, "max_length": MAX_LENGTH,
            "pooling": "last_token_transcript", "session": SESSION, "language": LANGUAGE}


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

    print("extracting last-token embeddings (one-time cost)...")
    embedder = HFEmbedder(MODEL_ID, device, MAX_LENGTH, load_mode=LOAD_MODE, pooling=POOLING)
    X = embedder.embed(texts, EXTRACT_BATCH)  # (N, d) on CPU

    save_dense_cache(CACHE_DIR, cache_config(), fingerprint, X, y)

    del embedder
    torch.cuda.empty_cache()
    return X, y


# ----------------------------------------------------------------------
# Classifier head (linear probe + input dropout)
# ----------------------------------------------------------------------
class LinearDropoutHead(nn.Module):
    """Dropout on the pooled embedding, then a single linear layer -> one logit."""

    def __init__(self, hidden_size: int, p: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (d,) one patient -> (1,) logit. Dropout is active only in train mode.
        return self.fc(self.drop(x))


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
    CACHE_DIR = embedding_cache_dir(MODEL_ID, "transcript_lasttoken", MAX_LENGTH, LANGUAGE)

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

    head = LinearDropoutHead(X.shape[1], p=DROPOUT)
    history = train_head(
        head, X_train, y_train, X_test, y_test, device,
        epochs=EPOCHS, lr=LR, accum_steps=ACCUM_STEPS, patience=PATIENCE,
    )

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
        "pooling": "last_token_transcript",
        "dropout": DROPOUT,
        "session": SESSION,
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
        results_dir(MODEL_ID, "last_token_dropout", MAX_LENGTH, SEED, LANGUAGE),
        model_name="last_token_dropout", config=config,
        history=history, m_default=m_default, m_tuned=m_tuned,
        n_train=len(train_idx), n_test=len(test_idx), criterion=THRESHOLD_CRITERION,
    )


if __name__ == "__main__":
    main()
