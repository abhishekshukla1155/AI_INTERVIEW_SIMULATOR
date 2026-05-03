import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pickle
import pandas as pd

class SimpleTokenizer:
    def __init__(self, vocab_size=5000, max_len=50):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_built = False
        
    def fit(self, texts):
        word_counts = {}
        for text in texts:
            for word in text.split():
                word_counts[word] = word_counts.get(word, 0) + 1
                
        # Sort words by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Take top vocab_size - 2 words
        for i, (word, _) in enumerate(sorted_words[:self.vocab_size - 2]):
            idx = i + 2
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            
        self.vocab_built = True
        
    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            seq = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in text.split()]
            # Pad or truncate (pre-padding)
            if len(seq) > self.max_len:
                seq = seq[:self.max_len]
            else:
                seq = [self.word2idx["<PAD>"]] * (self.max_len - len(seq)) + seq
            sequences.append(seq)
        return np.array(sequences)


class SiameseLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64):
        super(SiameseLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Set batch_first=True so input is (batch, seq, feature)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        
        # The output layer will take the concatenated features: u, v, |u-v|, u*v
        # each of size hidden_dim. So input is hidden_dim * 4
        self.fc1 = nn.Linear(hidden_dim * 4, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        # Final layer predicts a score between 0 and 1
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward_one(self, x):
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)
        
        # Mean pooling over valid tokens
        mask = (x != 0).unsqueeze(-1).float()
        sum_hidden = torch.sum(output * mask, dim=1)
        lengths = torch.clamp(mask.sum(dim=1), min=1.0)
        mean_hidden = sum_hidden / lengths
        
        return mean_hidden
        
    def forward(self, ref_seq, user_seq):
        ref_out = self.forward_one(ref_seq)
        user_out = self.forward_one(user_seq)
        
        # Enhanced interaction features
        diff = torch.abs(ref_out - user_out)
        mult = ref_out * user_out
        cat_features = torch.cat((ref_out, user_out, diff, mult), dim=1)
        
        x = self.fc1(cat_features)
        x = self.relu(x)
        x = self.dropout(x)
        score = self.fc2(x)
        score = self.sigmoid(score) # Bound to [0, 1]
        
        return score.squeeze(1)


class AnswerDataset(Dataset):
    def __init__(self, ref_seqs, user_seqs, scores):
        self.ref_seqs = torch.tensor(ref_seqs, dtype=torch.long)
        self.user_seqs = torch.tensor(user_seqs, dtype=torch.long)
        self.scores = torch.tensor(scores, dtype=torch.float32)
        
    def __len__(self):
        return len(self.scores)
        
    def __getitem__(self, idx):
        return self.ref_seqs[idx], self.user_seqs[idx], self.scores[idx]


class AnswerEvaluatorModel:
    def __init__(self, vocab_size=5000, max_len=50):
        self.tokenizer = SimpleTokenizer(vocab_size=vocab_size, max_len=max_len)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        print(f"Using device: {self.device}")

    def train(self, data, epochs=10, batch_size=32):
        print("Fitting Tokenizer...")
        # Fit tokenizer on all text
        all_texts = pd.concat([data['reference_answer'], data['user_answer']]).unique()
        self.tokenizer.fit(all_texts)
        
        print("Converting text to sequences...")
        ref_seqs = self.tokenizer.texts_to_sequences(data['reference_answer'])
        user_seqs = self.tokenizer.texts_to_sequences(data['user_answer'])
        # Normalize scores to [0, 1] for training
        scores = data['score'].values / 10.0
        
        from sklearn.model_selection import train_test_split
        indices = np.arange(len(scores))
        train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
        
        train_dataset = AnswerDataset(ref_seqs[train_idx], user_seqs[train_idx], scores[train_idx])
        val_dataset = AnswerDataset(ref_seqs[val_idx], user_seqs[val_idx], scores[val_idx])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        self.model = SiameseLSTM(vocab_size=self.tokenizer.vocab_size).to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        print("Starting training...")
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for ref_batch, user_batch, score_batch in train_loader:
                ref_batch = ref_batch.to(self.device)
                user_batch = user_batch.to(self.device)
                score_batch = score_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(ref_batch, user_batch)
                loss = criterion(outputs, score_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * ref_batch.size(0)
                
            train_loss /= len(train_loader.dataset)
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            sample_true = None
            sample_pred = None
            with torch.no_grad():
                for i, (ref_batch, user_batch, score_batch) in enumerate(val_loader):
                    ref_batch = ref_batch.to(self.device)
                    user_batch = user_batch.to(self.device)
                    score_batch = score_batch.to(self.device)
                    
                    outputs = self.model(ref_batch, user_batch)
                    loss = criterion(outputs, score_batch)
                    val_loss += loss.item() * ref_batch.size(0)
                    
                    if i == 0:
                        sample_true = score_batch[0].item() * 10.0
                        sample_pred = outputs[0].item() * 10.0
                        
            val_loss /= len(val_loader.dataset)
            
            print(f"Epoch {epoch+1}/{epochs} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")
            if sample_true is not None:
                print(f"  -> Sample Val True Score: {sample_true:.2f}/10.0 | Pred Score: {sample_pred:.2f}/10.0")
            
    def save_model(self, model_dir="saved_model"):
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
            
        torch.save(self.model.state_dict(), os.path.join(model_dir, "evaluator_lstm.pth"))
        
        with open(os.path.join(model_dir, "tokenizer.pkl"), 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Model and tokenizer saved to '{model_dir}/'")
        
    def load_model(self, model_dir="saved_model"):
        with open(os.path.join(model_dir, "tokenizer.pkl"), 'rb') as f:
            self.tokenizer = pickle.load(f)
            
        self.model = SiameseLSTM(vocab_size=self.tokenizer.vocab_size).to(self.device)
        self.model.load_state_dict(torch.load(os.path.join(model_dir, "evaluator_lstm.pth"), map_location=self.device))
        self.model.eval()
        print("Model and tokenizer loaded successfully.")
