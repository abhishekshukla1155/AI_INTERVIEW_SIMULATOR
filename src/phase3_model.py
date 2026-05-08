"""
phase3_model.py  –  Phase 3.6 Semantic Evaluator
=================================================

Architecture decision
---------------------
Base model: distilbert-base-uncased  (clean BERT weights, no relevance-ranking
bias unlike ms-marco which was pre-trained on passage retrieval and will always
favour high keyword overlap).

Training improvements
---------------------
* Loss: SmoothL1Loss (Huber) with DIFFERENTIAL weighting
    - Negative samples (score < 3)  →  weight 4.0   (fight keyword bias)
    - Paraphrase samples (score > 7) →  weight 2.5   (reinforce semantics)
    - Mid-range                       →  weight 1.0
* Gradient clipping at 1.0 to prevent exploding gradients
* Cosine LR scheduler with linear warmup
* Best-model early stopping on unweighted val loss
"""

import os
import copy
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from src.phase3_dataset import SemanticAnswerDataset


class SemanticEvaluatorModel:

    # Default: distilbert-base-uncased  (no domain bias)
    def __init__(self, model_name: str = "distilbert-base-uncased", device=None):
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device

        print(f"Using device: {self.device}")
        self.model_name = model_name
        self.tokenizer  = None
        self.model      = None

    # ──────────────────────────────────────────────────────────────────────────
    def initialize_base_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=1,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)

    # ──────────────────────────────────────────────────────────────────────────
    def _sample_weight(self, label: torch.Tensor) -> torch.Tensor:
        """
        Differential loss weights:
          - Negatives (≤ 3.0): 4.0   – punish wrong predictions on traps/reversals
          - Positives (≥ 7.0): 2.5   – reward correct paraphrase understanding
          - Mid-range          : 1.0
        """
        w = torch.ones_like(label)
        w = torch.where(label <= 3.0, torch.full_like(w, 4.0), w)
        w = torch.where(label >= 7.0, torch.full_like(w, 2.5), w)
        return w

    # ──────────────────────────────────────────────────────────────────────────
    def train(
        self,
        data,
        epochs: int    = 6,
        batch_size: int = 16,
        lr: float      = 2e-5,
        weight_decay: float = 0.01,
    ):
        if self.model is None:
            self.initialize_base_model()

        train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)

        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset   = SemanticAnswerDataset(val_data,   self.tokenizer)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

        total_steps    = len(train_loader) * epochs
        warmup_steps   = int(total_steps * 0.08)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        criterion = nn.SmoothL1Loss(reduction="none")

        best_val_loss   = float("inf")
        best_model_wts  = None

        print(f"\nStarting training for {epochs} epochs …")
        print(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

        for epoch in range(epochs):
            # ── Training ──────────────────────────────────────────────────────
            self.model.train()
            train_loss = 0.0

            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                encoding = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                labels   = batch["labels"].to(self.device)

                optimizer.zero_grad()

                outputs = self.model(**encoding)
                logits  = outputs.logits.squeeze(-1)   # raw regression output

                raw_loss = criterion(logits, labels)
                weights  = self._sample_weight(labels)
                loss     = (raw_loss * weights).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item() * labels.size(0)
                loop.set_postfix(loss=f"{loss.item():.4f}")

            train_loss /= len(train_loader.dataset)

            # ── Validation ────────────────────────────────────────────────────
            self.model.eval()
            val_loss    = 0.0
            sample_true = None
            sample_pred = None

            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    encoding = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                    labels   = batch["labels"].to(self.device)

                    outputs  = self.model(**encoding)
                    logits   = outputs.logits.squeeze(-1)

                    raw_loss = criterion(logits, labels)
                    val_loss += raw_loss.mean().item() * labels.size(0)

                    if i == 0:
                        sample_true = labels[0].item()
                        sample_pred = max(0.0, min(10.0, logits[0].item()))

            val_loss /= len(val_loader.dataset)

            # ── Early stopping / best-model save ──────────────────────────────
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_model_wts = copy.deepcopy(self.model.state_dict())
                marker = "  ← best"
            else:
                marker = ""

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f}{marker}"
            )
            if sample_true is not None:
                print(
                    f"  Sample val  →  true: {sample_true:.2f}  "
                    f"pred: {sample_pred:.2f}"
                )

        if best_model_wts:
            self.model.load_state_dict(best_model_wts)
            print("\nTraining complete. Best model weights restored.")

    # ──────────────────────────────────────────────────────────────────────────
    def save_model(self, model_dir: str = "saved_model_phase3"):
        os.makedirs(model_dir, exist_ok=True)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        print(f"Model saved to '{model_dir}/'")

    def load_model(self, model_dir: str = "saved_model_phase3"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, num_labels=1
        )
        self.model.to(self.device)
        self.model.eval()
        print("Transformer model loaded successfully.")
