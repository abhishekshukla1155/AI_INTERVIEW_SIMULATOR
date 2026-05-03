import torch
from torch.utils.data import Dataset
import pandas as pd

class SemanticAnswerDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        """
        Expects a DataFrame with 'question', 'reference_answer', 'user_answer', 'score'.
        """
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        question = str(row['question'])
        ref_ans = str(row['reference_answer'])
        user_ans = str(row['user_answer'])
        # Normalize score to [0, 1]
        score = float(row['score']) / 10.0
        
        # Cross-Encoder format:
        # We concatenate Question + Reference as the first sequence,
        # and User Answer as the second sequence.
        # The tokenizer automatically adds [CLS] and [SEP] tokens.
        # Format: [CLS] Question: ... Reference: ... [SEP] User: ... [SEP]
        text_a = f"Question: {question} Reference: {ref_ans}"
        text_b = f"User: {user_ans}"
        
        encoding = self.tokenizer(
            text_a,
            text_b,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(score, dtype=torch.float)
        }
