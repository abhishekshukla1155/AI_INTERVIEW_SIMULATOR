"""
phase3_model.py — Phase 3.6 Semantic Evaluator Training Engine

Key Improvements over previous version:
  1. Dual loss: SmoothL1Loss (regression) + MarginRankingLoss (contrastive)
     - Regression loss teaches absolute score prediction
     - Margin loss teaches RELATIVE ordering: paraphrase > trap
     - This directly fights keyword bias because the model must score
       a trap LOWER than a paraphrase even if both share keywords
  2. Gradient clipping (max_norm=1.0) for training stability
  3. Label smoothing via score_noise to prevent overfit on exact labels
  4. Separate tracking of sample_true/sample_pred for diagnostics
"""

import os
import copy
import torch
import torch.nn as nn
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from src.phase3_dataset import SemanticAnswerDataset


class SemanticEvaluatorModel:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device=None):
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")
        self.model_name = model_name
        self.tokenizer  = None
        self.model      = None

    # ------------------------------------------------------------------
    def initialize_base_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=1,
            ignore_mismatched_sizes=True   # allow head re-init
        )
        self.model.to(self.device)

    # ------------------------------------------------------------------
    def _build_margin_pairs(self, labels, logits):
        """
        Build contrastive (high, low) pairs within a batch.
        For every (i, j) pair where label[i] - label[j] > MARGIN_THRESHOLD,
        we enforce logit[i] > logit[j] + margin.

        Returns loss tensor (scalar) or None if no valid pairs found.
        """
        LABEL_MARGIN = 3.0   # pairs with score gap > 3 are used
        PRED_MARGIN  = 2.0   # we want prediction gap to be at least 2

        margin_criterion = nn.MarginRankingLoss(margin=PRED_MARGIN, reduction='mean')

        highs, lows, targets = [], [], []
        n = labels.size(0)
        for i in range(n):
            for j in range(n):
                if i != j and (labels[i] - labels[j]) > LABEL_MARGIN:
                    highs.append(logits[i].unsqueeze(0))
                    lows.append(logits[j].unsqueeze(0))
                    targets.append(torch.tensor(1.0, device=self.device))

        if not highs:
            return None

        highs   = torch.cat(highs)
        lows    = torch.cat(lows)
        targets = torch.stack(targets)
        return margin_criterion(highs, lows, targets)

    # ------------------------------------------------------------------
    def train(self, data, epochs=6, batch_size=16, lr=2e-5,
              weight_decay=0.01, margin_loss_weight=0.4):
        """
        Train the semantic evaluator.

        Args:
            margin_loss_weight: Weight of contrastive margin loss (0 = pure regression).
                                0.4 means 60% regression + 40% margin.
        """
        if self.model is None:
            self.initialize_base_model()

        train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)
        print(f"Train: {len(train_data)} | Val: {len(val_data)}")

        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset   = SemanticAnswerDataset(val_data,   self.tokenizer)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=False)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                                  num_workers=0, pin_memory=False)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * 0.12)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        # --- Loss Functions ---
        # SmoothL1 (Huber) for regression — robust to outliers in synthetic labels
        regression_criterion = nn.SmoothL1Loss(reduction='none')

        best_val_loss = float('inf')
        best_model_wts = None
        sample_true = sample_pred = None

        print(f"\nStarting training: {epochs} epochs, lr={lr}, batch={batch_size}")
        print(f"Loss = {1-margin_loss_weight:.0%} regression + {margin_loss_weight:.0%} contrastive margin\n")

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            n_batches  = 0

            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                encoding = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                labels   = batch['labels'].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(**encoding)
                logits  = outputs.logits.squeeze(-1)

                # --- Regression Loss (weighted) ---
                raw_loss = regression_criterion(logits, labels)
                # Asymmetric weighting:
                #  6x for role-reversals (score < 2.0) — highest priority
                #  3x for keyword traps  (score 2.0–4.0)
                #  2x for paraphrases    (score >= 8.0)
                #  1x for partials and easy negatives
                weights = torch.where(labels < 2.0,  6.0,
                          torch.where(labels < 4.0,  3.0,
                          torch.where(labels >= 8.0, 2.0, 1.0)))
                reg_loss = (raw_loss * weights).mean()

                # --- Contrastive Margin Loss ---
                margin_loss = self._build_margin_pairs(labels, logits)

                # --- Combined Loss ---
                if margin_loss is not None:
                    loss = (1 - margin_loss_weight) * reg_loss + margin_loss_weight * margin_loss
                else:
                    loss = reg_loss

                loss.backward()
                # Gradient clipping — prevents exploding gradients on hard negatives
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()
                n_batches  += 1
                loop.set_postfix(loss=f"{loss.item():.4f}")

            avg_train_loss = train_loss / n_batches

            # --- Validation ---
            self.model.eval()
            val_loss  = 0.0
            n_val_batches = 0

            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    encoding = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                    labels   = batch['labels'].to(self.device)

                    outputs = self.model(**encoding)
                    logits  = outputs.logits.squeeze(-1)

                    raw_loss = regression_criterion(logits, labels)
                    val_loss += raw_loss.mean().item()
                    n_val_batches += 1

                    if i == 0:
                        sample_true = labels[0].item()
                        sample_pred = logits[0].item()

            avg_val_loss = val_loss / max(n_val_batches, 1)

            if avg_val_loss < best_val_loss:
                best_val_loss  = avg_val_loss
                best_model_wts = copy.deepcopy(self.model.state_dict())
                saved_marker   = " ← best"
            else:
                saved_marker = ""

            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f}{saved_marker}")
            if sample_true is not None:
                print(f"  → Val Sample | True: {sample_true:.2f}  Pred: {min(max(sample_pred, 0), 10):.2f}")

        if best_model_wts:
            self.model.load_state_dict(best_model_wts)
            print("\nTraining complete. Best model weights restored.")

    # ------------------------------------------------------------------
    def save_model(self, model_dir="saved_model_phase3"):
        os.makedirs(model_dir, exist_ok=True)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        print(f"Model saved to '{model_dir}/'")

    def load_model(self, model_dir="saved_model_phase3"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, num_labels=1, ignore_mismatched_sizes=True
        )
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded from '{model_dir}/'")
