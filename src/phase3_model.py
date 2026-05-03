import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from src.phase3_dataset import SemanticAnswerDataset

class SemanticEvaluatorModel:
    def __init__(self, model_name="distilbert-base-uncased", device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.sigmoid = nn.Sigmoid()
        
    def initialize_base_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # We use num_labels=1 for Regression
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=1)
        self.model.to(self.device)

    def train(self, data, epochs=3, batch_size=16, lr=2e-5):
        if self.model is None:
            self.initialize_base_model()
            
        # Split data
        train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)
        
        train_dataset = SemanticAnswerDataset(train_data, self.tokenizer)
        val_dataset = SemanticAnswerDataset(val_data, self.tokenizer)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        print("Starting Transformer training...")
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            
            # Using tqdm for progress tracking
            loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in loop:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                # Apply Sigmoid to bound outputs to [0, 1]
                logits = self.sigmoid(outputs.logits.squeeze(-1))
                
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * input_ids.size(0)
                loop.set_postfix(loss=loss.item())
                
            train_loss /= len(train_loader.dataset)
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            sample_true = None
            sample_pred = None
            
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = self.sigmoid(outputs.logits.squeeze(-1))
                    
                    loss = criterion(logits, labels)
                    val_loss += loss.item() * input_ids.size(0)
                    
                    if i == 0:
                        sample_true = labels[0].item() * 10.0
                        sample_pred = logits[0].item() * 10.0
                        
            val_loss /= len(val_loader.dataset)
            
            print(f"Epoch {epoch+1}/{epochs} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")
            if sample_true is not None:
                print(f"  -> Sample Val True Score: {sample_true:.2f}/10.0 | Pred Score: {sample_pred:.2f}/10.0")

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
