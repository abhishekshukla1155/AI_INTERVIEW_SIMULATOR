import torch
from src.augment_dataset import clean_text
from src.phase3_model import SemanticEvaluatorModel

def predict_semantic_score(question, reference_answer, user_answer, evaluator=None, model_dir="saved_model_phase3"):
    """
    Predicts the semantic similarity and logical correctness score (0-10).
    Includes post-processing calibration for completeness (length ratio) and logic.
    """
    if evaluator is None:
        evaluator = SemanticEvaluatorModel()
        try:
            evaluator.load_model(model_dir)
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

    # Clean text
    clean_q = clean_text(question)
    clean_ref = clean_text(reference_answer)
    clean_user = clean_text(user_answer)

    # Cross-Encoder Input Format
    text_a = f"Question: {clean_q} Reference: {clean_ref}"
    text_b = f"User: {clean_user}"
    
    encoding = evaluator.tokenizer(
        text_a,
        text_b,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    encoding = {k: v.to(evaluator.device) for k, v in encoding.items()}

    # Model Prediction
    evaluator.model.eval()
    with torch.no_grad():
        outputs = evaluator.model(**encoding)
        # Apply Sigmoid and Scale to 0-10
        predicted_score = torch.sigmoid(outputs.logits.squeeze(-1)).item() * 10.0
        
    # --- Inference Calibration (Fix 6) ---
    ref_words = clean_ref.split()
    user_words = clean_user.split()
    
    # 1. Length Ratio Calibration
    length_ratio = len(user_words) / max(1, len(ref_words))
    
    # If score is high but answer is significantly shorter, penalize for incompleteness
    if predicted_score > 7.0 and length_ratio < 0.5:
        # Graded penalty instead of hard -2
        penalty = 2.0 * (0.5 - length_ratio) / 0.5
        predicted_score -= penalty

    # 2. Keyword Negation Calibration
    # If user uses "not" or "never" but reference doesn't, penalize logic
    negation_keywords = {'not', 'never', 'no', 'cannot', "n't", 'false'}
    user_has_negation = any(w in negation_keywords for w in user_words)
    ref_has_negation = any(w in negation_keywords for w in ref_words)
    
    if user_has_negation and not ref_has_negation:
        # Heavily penalize unexpected negation (likely logic flip)
        predicted_score *= 0.7
        
    # Clip final score
    predicted_score = max(0.0, min(10.0, predicted_score))
    
    return {
        "score": round(predicted_score, 2),
        "reference_answer": reference_answer,
        "user_answer": user_answer,
        "completeness_ratio": round(length_ratio, 2)
    }
