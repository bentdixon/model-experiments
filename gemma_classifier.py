"""
Extracts patient-level embeddings from Gemma's last hidden state
and trains a linear classifier for CHR vs. HC prediction.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, AutoModelForCausalLM
from typing import List, Tuple


class TranscriptDataset(Dataset):
    """
    Args:
        transcripts: List of patients, each a list of utterance strings.
        labels:      CHR=1, HC=0 per patient.
    """

    def __init__(self, transcripts: List[List[str]], labels: List[int]):
        assert len(transcripts) == len(labels)
        self.transcripts = [" ".join(t) for t in transcripts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.transcripts[idx], self.labels[idx]

class GemmaCHRClassifier(nn.Module):
    """
    Frozen Gemma backbone + trainable linear classification head.

    Embedding: last hidden state at the final token position.
    Classifier: Linear(hidden_size -> 1) + BCEWithLogitsLoss.
    """

    def __init__(self, model_id: str):
        super().__init__()

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map="auto",
        )

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1)

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def _embed(self, text: str) -> torch.Tensor:
        """
        Tokenize text, run forward pass, return last-token hidden state.
        Shape: (1, hidden_size)
        """
        messages = [{"role": "user", "content": text}]
        formatted = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        inputs = self.processor(text=formatted, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.backbone(**inputs, output_hidden_states=True)

        # hidden_states[-1]: (1, seq_len, hidden_size) -> last token
        return outputs.hidden_states[-1][:, -1, :]

    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Args:
            texts: Batch of transcript strings.
        Returns:
            logits: (batch_size, 1)
        """
        embeddings = torch.cat([self._embed(t) for t in texts], dim=0)
        return self.classifier(embeddings)


class Trainer:
    """
    Minimal training loop for the classification head.

    Args:
        model:      GemmaCHRClassifier instance.
        dataset:    TranscriptDataset.
        lr:         Learning rate for AdamW.
        epochs:     Number of full passes over the dataset.
        batch_size: Patients per gradient step.
    """

    def __init__(
        self,
        model: GemmaCHRClassifier,
        dataset: TranscriptDataset,
        lr: float = 1e-3,
        epochs: int = 10,
        batch_size: int = 4,
    ):
        self.model = model
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.epochs = epochs

    def train(self):
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for texts, labels in self.loader:
                labels = labels.float().unsqueeze(1).to(self.model.device)
                logits = self.model(list(texts))
                loss = self.loss_fn(logits, labels)
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                total_loss += loss.item()
            print(f"Epoch {epoch + 1}/{self.epochs}  loss={total_loss / len(self.loader):.4f}")


def predict(model: GemmaCHRClassifier, transcript: List[str]) -> float:
    """Return P(CHR) for a single patient transcript."""
    model.eval()
    text = " ".join(transcript)
    with torch.no_grad():
        logit = model([text])
    return torch.sigmoid(logit).item()


if __name__ == "__main__":
    MODEL_ID = "google/gemma-4-E2B-it"

    # Placeholder data — replace with real transcripts and labels
    transcripts = [
        ["I feel like people are watching me.", "Things seem different lately."],
        ["I slept well last night.", "Work has been going fine."],
    ]
    labels = [1, 0]  # CHR=1, HC=0

    dataset = TranscriptDataset(transcripts, labels)
    model = GemmaCHRClassifier(MODEL_ID)
    trainer = Trainer(model, dataset, lr=1e-3, epochs=5, batch_size=2)

    trainer.train()

    prob = predict(model, transcripts[0])
    print(f"P(CHR) = {prob:.3f}")