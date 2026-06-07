"""
CHR vs. HC linear probe on a frozen Gemma base model.

Pipeline:
  1. Concatenate each patient's participant utterances into one string.
  2. Run the FROZEN base model (no chat template) over raw text.
  3. Extract a patient embedding via masked mean-pooling of the last
     hidden state over content tokens (padding excluded).
  4. Cache all embeddings once, then train a Linear(hidden -> 1) head
     with BCEWithLogitsLoss.
  5. Stratified 80/20 train/test split; report test AUROC + accuracy.

Notes:
  - AutoModel / AutoTokenizer (base model), NOT AutoModelForCausalLM /
    AutoProcessor. We want raw representations, no generation, no template.
  - Embeddings are extracted ONCE under torch.no_grad(). The backbone never
    trains, so re-running it every epoch would be wasted compute.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from labl.transcripts import Transcript
from typing import List, Tuple

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
GPU = 0
MODEL_ID = "google/gemma-4-E2B"   # base model (no instruction tuning)
MAX_LENGTH = 8192                  # truncate long transcripts to avoid OOM
EXTRACT_BATCH = 8                  # transcripts per forward pass during extraction
TRAIN_BATCH = 16                  # embeddings per gradient step
LR = 1e-3
EPOCHS = 30
TEST_SIZE = 0.20
SEED = 42

TRANSCRIPT_DIR = (
    "/data/data/wolfflab/Data/AMPSCZ_NDA_release_4/sorted_transcripts/open"
)


# Embedding extraction (frozen backbone, run once)
class GemmaEmbedder:
    """
    Wraps a frozen Gemma base model and turns raw text into one vector
    per input via masked mean-pooling over the last hidden state.

    masked mean-pooling: average the per-token hidden vectors, but only
    over real tokens. The attention mask is 1 for real tokens and 0 for
    padding, so multiplying by it and dividing by its sum gives the mean
    over content only.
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
    def embed_batch(self, texts: List[str]) -> torch.Tensor:
        """
        Returns: (len(texts), hidden_size) float32 tensor on CPU.
        """
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(self.device)

        out = self.model(**enc)               # no output_hidden_states needed
        last = out.last_hidden_state          # (B, seq_len, hidden)

        mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)  # (B, seq_len, 1)
        summed = (last * mask).sum(dim=1)                          # (B, hidden)
        counts = mask.sum(dim=1).clamp(min=1)                      # (B, 1)
        mean_pooled = summed / counts                              # (B, hidden)

        return mean_pooled.float().cpu()

    def embed_all(self, texts: List[str], batch_size: int) -> torch.Tensor:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            chunks.append(self.embed_batch(batch))
            print(f"  embedded {min(i + batch_size, len(texts))}/{len(texts)}")
        return torch.cat(chunks, dim=0)


class LinearHead(nn.Module):
    """Single linear layer mapping a pooled embedding to one logit."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)  # (B, 1)


def train_head(head: nn.Module, X_train: torch.Tensor, y_train: torch.Tensor, device: str) -> None:
    head.to(device)
    ds = TensorDataset(X_train, y_train)
    loader = DataLoader(ds, batch_size=TRAIN_BATCH, shuffle=True)
    optim = torch.optim.AdamW(head.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    head.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            logits = head(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optim.step()
            optim.zero_grad()
            total += loss.item()
        print(f"epoch {epoch + 1:02d}/{EPOCHS}  loss={total / len(loader):.4f}")


@torch.no_grad()
def evaluate(head: nn.Module, X_test: torch.Tensor, y_test: torch.Tensor, device: str) -> Tuple[float, float]:
    head.eval()
    logits = head(X_test.to(device)).squeeze(1).cpu()
    probs = torch.sigmoid(logits).numpy()
    preds = (probs >= 0.5).astype(int)
    y = y_test.numpy().astype(int)

    auroc = roc_auc_score(y, probs)
    acc = accuracy_score(y, preds)
    return auroc, acc


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # --- load transcripts ---
    Transcript.set_directory_path(TRANSCRIPT_DIR)
    texts: List[str] = []
    labels: List[int] = []
    for t in Transcript.list_transcripts():
        utterances = [line.text for line in t.participant_lines]
        if not utterances:
            continue
        texts.append(" ".join(utterances))
        labels.append(1 if t.group_status.name == "CHR" else 0)

    y = np.array(labels, dtype=np.float32)
    print(f"loaded {len(texts)} transcripts  "
          f"(CHR={int(y.sum())}, HC={int((y == 0).sum())})")

    # --- extract embeddings once (frozen backbone) ---
    embedder = GemmaEmbedder(MODEL_ID, device)
    print("extracting embeddings...")
    X = embedder.embed_all(texts, EXTRACT_BATCH)  # (N, hidden) on CPU
    y_t = torch.from_numpy(y)

    # free the backbone before training the head
    del embedder
    torch.cuda.empty_cache()

    # --- stratified 80/20 split ---
    # stratify=y keeps the CHR/HC ratio the same in train and test.
    idx = np.arange(len(texts))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, random_state=SEED, shuffle=True
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_t[train_idx], y_t[test_idx]
    print(f"train={len(train_idx)}  test={len(test_idx)}")

    # --- train head ---
    head = LinearHead(X.shape[1])
    train_head(head, X_train, y_train, device)

    # --- evaluate ---
    auroc, acc = evaluate(head, X_test, y_test, device)
    print(f"\nTEST  AUROC={auroc:.3f}  accuracy={acc:.3f}")


if __name__ == "__main__":
    main()