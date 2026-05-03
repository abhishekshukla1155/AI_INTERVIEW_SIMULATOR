import os
import copy
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from src.phase3_dataset import SemanticAnswerDataset

class SemanticEvaluatorModel:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        
    def initialize_base_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # num_labels=1 for Regression
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=1)
        self.model.to(self.device)

    def train(self, data, epochs=5, batch_size=16, lr=2e-5, weight_decay=0.01):
        if self.model is None:
            self.initialize_base_model()
            
        # Split data
        train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)
        
        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset = SemanticAnswerDataset(val_data, self.tokenizer)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
        )
        
        # Robust loss: Huber Loss / SmoothL1Loss with weighting
        criterion = nn.SmoothL1Loss(reduction='none')
        
        best_val_loss = float('inf')
        best_model_wts = None
        
        print(f"Starting Transformer training for {epochs} epochs...")
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            
            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                encoding = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(**encoding)
                logits = outputs.logits.squeeze(-1)
                
                # Apply HEAVY weights to focus on Traps/Negatives (to fight keyword bias)
                raw_loss = criterion(logits, labels)
                weights = torch.where(labels < 4.0, 5.0, 1.0) # 5x weight for traps
                loss = (raw_loss * weights).mean()
                
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item() * encoding['input_ids'].size(0)
                loop.set_postfix(loss=loss.item())
                
            train_loss /= len(train_loader.dataset)
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    encoding = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                    labels = batch['labels'].to(self.device)
                    
                    outputs = self.model(**encoding)
                    logits = outputs.logits.squeeze(-1)
                    
                    raw_loss = criterion(logits, labels)
                    # We use unweighted loss for validation monitoring
                    val_loss += raw_loss.mean().item() * encoding['input_ids'].size(0)
                    
                    if i == 0:
                        sample_true = labels[0].item()
                        sample_pred = logits[0].item()
                        
            val_loss /= len(val_loader.dataset)
            
            # Save best weights
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_wts = copy.deepcopy(self.model.state_dict())
                print(f"  [New Best] Epoch {epoch+1} saved.")
            
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            if sample_true is not None:
                print(f"  -> Sample Val True: {sample_true:.2f} | Pred: {sample_pred:.2f}")

        if best_model_wts:
            self.model.load_state_dict(best_model_wts)
            print("Training complete. Best model weights restored.")

    def save_model(self, model_dir="saved_model_phase3"):
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        print(f"Transformer model and tokenizer saved to '{model_dir}/'")

    def load_model(self, model_dir="saved_model_phase3"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=1)
        self.model.to(self.device)
        self.model.eval()
        print("Transformer model loaded successfully.")
