import re
import pandas as pd
import numpy as np
import random

def clean_text(text):
    """
    Basic text preprocessing:
    - Lowercase
    - Remove punctuation
    - Clean extra spaces
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text

def generate_partial_answer(text):
    """
    Truncates the answer to simulate a partially correct answer.
    Returns the truncated text and a calculated score.
    """
    words = text.split()
    if len(words) <= 3:
        return text, random.uniform(8.0, 10.0) # Too short to truncate meaningfully
    
    # Keep anywhere between 30% to 70% of the words
    keep_ratio = random.uniform(0.3, 0.7)
    keep_len = max(1, int(len(words) * keep_ratio))
    
    score = 2.0 + (keep_ratio * 8.0) # Score between 4.4 and 7.6
    
    return " ".join(words[:keep_len]), score

def prepare_dataset(csv_path):
    """
    Loads the dataset, cleans the text, and generates labeled data with scores (0.0 to 10.0).
    """
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    df['question'] = df['question'].apply(clean_text)
    df['answer'] = df['answer'].apply(clean_text)
    
    # 1. Exact Matches (Score 10.0)
    exact_samples = pd.DataFrame({
        'question': df['question'],
        'reference_answer': df['answer'],
        'user_answer': df['answer'],
        'score': [random.uniform(9.0, 10.0) for _ in range(len(df))]
    })
    
    # 2. Partial Matches (Score 5.0 to 7.0)
    # We apply the truncation function to the answers
    partial_results = df['answer'].apply(generate_partial_answer)
    partial_samples = pd.DataFrame({
        'question': df['question'],
        'reference_answer': df['answer'],
        'user_answer': partial_results.apply(lambda x: x[0]),
        'score': partial_results.apply(lambda x: x[1])
    })
    
    # 3. Incorrect Matches (Score 0.0 to 3.0)
    # We shuffle the answers to pair questions with completely wrong answers
    incorrect_samples = pd.DataFrame({
        'question': df['question'],
        'reference_answer': df['answer'],
        'user_answer': df['answer'].sample(frac=1).reset_index(drop=True),
        'score': [random.uniform(0.0, 3.0) for _ in range(len(df))]
    })
    
    # Combine and shuffle
    labeled_data = pd.concat([exact_samples, partial_samples, incorrect_samples], ignore_index=True)
    labeled_data = labeled_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Dataset prepared with {len(labeled_data)} samples.")
    print(f"- Exact: {len(exact_samples)}, Partial: {len(partial_samples)}, Incorrect: {len(incorrect_samples)}")
    
    return labeled_data
