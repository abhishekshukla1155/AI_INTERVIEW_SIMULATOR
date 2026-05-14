"""
phase3_dataset.py  –  Phase 3.6
================================
Input format for distilbert-base-uncased Cross-Encoder:

  [CLS] Question: <q> [SEP] Reference: <ref> [SEP] User: <user> [SEP]

We feed the full triple as a single tokenizer call (sentence-pair style),
which gives DistilBERT's attention mechanism access to ALL three texts
simultaneously so it can do deep cross-attention.
"""

import torch
from torch.utils.data import Dataset


class SemanticAnswerDataset(Dataset):
    """
    Expects a DataFrame with columns:
        question, reference_answer, user_answer, score (0–10 float)
    """

    def __init__(self, dataframe, tokenizer, max_length: int = 128):
        self.data       = dataframe.reset_index(drop=True)
        self.tokenizer  = tokenizer
        self.max_length = max_length  # 128 is sufficient for most answers and faster

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        question  = str(row["question"])
        ref_ans   = str(row["reference_answer"])
        user_ans  = str(row["user_answer"])
        score     = float(row["score"])          # kept in [0, 10]

        # ── Cross-Encoder input ───────────────────────────────────────────────
        # text_a: contains the "question" and the "reference answer"
        # text_b: the "user's answer"
        # The model must learn to compare text_b against text_a semantically.
        text_a = f"Question: {question} Reference: {ref_ans}"
        text_b = f"User: {user_ans}"

        encoding = self.tokenizer(
            text_a,
            text_b,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        item = {key: val.flatten() for key, val in encoding.items()}
        item["labels"] = torch.tensor(score / 10.0, dtype=torch.float)
        
        # Pass sample type if present (needed for targeted ranking)
        if "type" in self.data.columns:
            item["types"] = str(row["type"])
            
        return item
