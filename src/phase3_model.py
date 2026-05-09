"""
phase3_model.py  –  Phase 3.7 Semantic & Logical Evaluator
=========================================================

Upgrades:
1. Pairwise Ranking Loss (MarginRankingLoss) to enforce ordering (Exact > Partial > Wrong).
2. Logical Penalty (False Positive Penalty) to suppress high scores for logical errors.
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

    def initialize_base_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=1,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)

    def _sample_weight(self, label: torch.Tensor) -> torch.Tensor:
        """
        Negatives (<= 3.0): 4.0
        Positives (>= 7.0): 2.5
        Mid-range: 1.0
        """
        w = torch.ones_like(label)
        w = torch.where(label <= 3.0, torch.full_like(w, 4.0), w)
        w = torch.where(label >= 7.0, torch.full_like(w, 2.5), w)
        return w

    def train(
        self,
        data,
        epochs: int    = 6,
        batch_size: int = 16,
        lr: float      = 2e-5,
        weight_decay: float = 0.01,
        margin: float = 1.0,
        alpha_ranking: float = 0.5,
        alpha_logical: float = 2.0
    ):
        if self.model is None:
            self.initialize_base_model()

        train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)

        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset   = SemanticAnswerDataset(val_data,   self.tokenizer)

        # Shuffle=True is critical for random pairing
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        total_steps    = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps,
        )

        # Losses
        reg_criterion = nn.SmoothL1Loss(reduction="none")
        ranking_criterion = nn.MarginRankingLoss(margin=margin)

        best_val_loss   = float("inf")
        best_model_wts  = None

        print(f"\nStarting Phase 3.7 training for {epochs} epochs …")

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0

            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                encoding = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                labels   = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(**encoding)
                logits  = outputs.logits.squeeze(-1)

                # 1. Regression Loss (Weighted)
                raw_reg_loss = reg_criterion(logits, labels)
                weights = self._sample_weight(labels)
                reg_loss = (raw_reg_loss * weights).mean()

                # 2. Logical Correctness Penalty (False Positive Penalty)
                # If predicted > 7 but label < 3, apply heavy penalty
                fp_mask = (logits > 7.0) & (labels < 3.0)
                logical_penalty = 0.0
                if fp_mask.any():
                    logical_penalty = (logits[fp_mask] - labels[fp_mask]).pow(2).mean() * alpha_logical

                # 3. Pairwise Ranking Loss
                # We shift the batch by 1 to create random pairs within the same batch
                ranking_loss = 0.0
                if labels.size(0) > 1:
                    logits1 = logits[:-1]
                    logits2 = logits[1:]
                    labels1 = labels[:-1]
                    labels2 = labels[1:]
                    
                    # target = 1 if labels1 > labels2, else -1
                    # ignore pairs where labels are too close
                    mask = torch.abs(labels1 - labels2) > 1.0
                    if mask.any():
                        target = torch.where(labels1[mask] > labels2[mask], 1.0, -1.0).to(self.device)
                        ranking_loss = ranking_criterion(logits1[mask], logits2[mask], target) * alpha_ranking

                total_loss = reg_loss + logical_penalty + ranking_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                train_loss += total_loss.item() * labels.size(0)
                loop.set_postfix(loss=f"{total_loss.item():.4f}")

            train_loss /= len(train_loader.dataset)

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    encoding = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                    labels   = batch["labels"].to(self.device)
                    outputs  = self.model(**encoding)
                    logits   = outputs.logits.squeeze(-1)
                    val_loss += reg_criterion(logits, labels).mean().item() * labels.size(0)

            val_loss /= len(val_loader.dataset)

            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_model_wts = copy.deepcopy(self.model.state_dict())
                print(f"  [New Best] Epoch {epoch+1} saved.")

            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if best_model_wts:
            self.model.load_state_dict(best_model_wts)
            print("Training complete. Best model weights restored.")

    def save_model(self, model_dir: str = "saved_model_phase3"):
        os.makedirs(model_dir, exist_ok=True)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)

    def load_model(self, model_dir: str = "saved_model_phase3"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=1)
        self.model.to(self.device)
        self.model.eval()
