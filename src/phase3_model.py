"""
phase3_model.py  –  Phase 3.8 Optimized Semantic & Logical Evaluator
===================================================================

Optimizations:
1. Frozen Encoder: Freeze base DistilBERT layers, train only the head (3x faster).
2. Increased Batch Size: batch_size=16 for better GPU utilization.
3. Early Stopping: Stop after 2 epochs without improvement.
4. Smooth Learning: Adjusted learning rate and warmup.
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

    def initialize_base_model(self, partial_freeze: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=1,
            ignore_mismatched_sizes=True,
        )
        
        if partial_freeze:
            print(f"[Model] Applying Partial Freeze (Layers 0 & 1)...")
            # Freeze embeddings and early layers
            for name, param in self.model.distilbert.named_parameters():
                if "embeddings" in name or "layer.0" in name or "layer.1" in name:
                    param.requires_grad = False
                
        self.model.to(self.device)

    def _sample_weight(self, label: torch.Tensor) -> torch.Tensor:
        """
        Stronger penalty for wrong logic (labels < 0.3)
        """
        w = torch.ones_like(label)
        w = torch.where(label <= 0.3, torch.full_like(w, 3.0), w)
        w = torch.where(label >= 0.7, torch.full_like(w, 2.5), w)
        return w

    def train(
        self,
        data,
        epochs: int    = 6,
        batch_size: int = 16,
        lr: float      = 2e-5, # Standard fine-tuning LR
        weight_decay: float = 0.01,
        margin: float = 0.1,
        alpha_ranking: float = 0.5,
        alpha_logical: float = 8.0, 
        partial_freeze: bool = False # Disabled by default for maximum capacity
    ):
        if self.model is None:
            self.initialize_base_model(partial_freeze=partial_freeze)

        train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)

        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset   = SemanticAnswerDataset(val_data,   self.tokenizer)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay
        )

        total_steps    = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps,
        )

        reg_criterion = nn.MSELoss(reduction="none")

        best_val_loss   = float("inf")
        best_model_wts  = None
        patience = 2
        no_improve_epochs = 0

        print(f"\nStarting Optimized Phase 3.8 training for {epochs} epochs …")

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0

            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                encoding = {k: v.to(self.device) for k, v in batch.items() if k not in ["labels", "types"]}
                labels   = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(**encoding)
                
                logits  = torch.sigmoid(outputs.logits.squeeze(-1))

                # 1. Weighted Regression Loss
                raw_reg_loss = reg_criterion(logits, labels)
                weights = self._sample_weight(labels)
                reg_loss = (raw_reg_loss * weights).mean()

                # 2. Logical Penalty
                fp_mask = (logits > 0.7) & (labels < 0.3)
                logical_penalty = 0.0
                if fp_mask.any():
                    logical_penalty = ((logits - labels)**2)[fp_mask].mean() * alpha_logical

                # 3. Targeted Pairwise Ranking Loss (Correct > Reversal)
                pair_loss = 0.0
                if labels.size(0) > 1 and "types" in batch:
                    types = batch["types"]
                    correct_idx = [i for i, t in enumerate(types) if t == "exact" or labels[i] > 0.8]
                    reversal_idx = [i for i, t in enumerate(types) if t == "reversal"]
                    
                    if correct_idx and reversal_idx:
                        curr_pair_loss = 0.0
                        pair_count = 0
                        for ci in correct_idx:
                            for ri in reversal_idx:
                                # Margin = 0.5 as requested
                                curr_pair_loss += torch.relu(0.5 - (logits[ci] - logits[ri]))
                                pair_count += 1
                        
                        if pair_count > 0:
                            pair_loss = curr_pair_loss / pair_count

                # Final Combined Loss
                total_loss = reg_loss + logical_penalty + 0.5 * pair_loss
                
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
                    encoding = {k: v.to(self.device) for k, v in batch.items() if k not in ["labels", "types"]}
                    labels   = batch["labels"].to(self.device)
                    outputs  = self.model(**encoding)
                    logits   = torch.sigmoid(outputs.logits.squeeze(-1))
                    val_loss += reg_criterion(logits, labels).mean().item() * labels.size(0)

            val_loss /= len(val_loader.dataset)

            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_model_wts = copy.deepcopy(self.model.state_dict())
                print(f"  [New Best] Val Loss improved to {val_loss:.4f}. Model weights saved.")
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= patience:
                    print(f"  [Early Stopping] Val Loss did not improve for {patience} epochs. Stopping...")
                    break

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
