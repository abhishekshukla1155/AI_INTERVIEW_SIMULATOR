"""
phase3_predict.py — Clean prediction interface for Phase 3.6 semantic evaluator.
"""

import torch
from src.augment_dataset import clean_text
from src.phase3_model    import SemanticEvaluatorModel


def predict_semantic_score(question, reference_answer, user_answer,
                           evaluator=None, model_dir="saved_model_phase3"):
    """
    Predict semantic similarity score on a 0–10 scale.

    Args:
        question          : The interview question asked.
        reference_answer  : The ground-truth / model answer.
        user_answer       : The candidate's response to evaluate.
        evaluator         : Pre-loaded SemanticEvaluatorModel (avoids re-loading).
        model_dir         : Directory to load saved model from if evaluator=None.

    Returns:
        dict with keys: score (float 0–10), reference_answer, user_answer
    """
    if evaluator is None:
        evaluator = SemanticEvaluatorModel()
        try:
            evaluator.load_model(model_dir)
        except Exception as e:
            print(f"[ERROR] Could not load model: {e}")
            return None

    # ── Preprocess ────────────────────────────────────────────────────
    q    = clean_text(question)
    ref  = clean_text(reference_answer)
    user = clean_text(user_answer)

    # ── Tokenize — same format as training ───────────────────────────
    text_a = f"Question: {q} Reference: {ref}"
    text_b = f"User: {user}"

    encoding = evaluator.tokenizer(
        text_a, text_b,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    encoding = {k: v.to(evaluator.device) for k, v in encoding.items()}

    # ── Inference ─────────────────────────────────────────────────────
    evaluator.model.eval()
    with torch.no_grad():
        outputs = evaluator.model(**encoding)
        raw_score = outputs.logits.squeeze(-1).item()

    # Clip to [0, 10] — raw logits can drift out of range
    score = round(max(0.0, min(10.0, raw_score)), 2)

    return {
        "score":            score,
        "reference_answer": reference_answer,
        "user_answer":      user_answer,
    }
