import torch
from src.augment_dataset import clean_text
from src.phase3_model import SemanticEvaluatorModel

def predict_semantic_score(question, reference_answer, user_answer, evaluator=None, model_dir="saved_model_phase3"):
    """
    Predicts the semantic similarity and logical correctness score (0-10).
    Includes post-processing calibration for completeness (length ratio).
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
        predicted_score = outputs.logits.squeeze(-1).item()
        
    # --- Post-processing Calibration (Completeness Awareness) ---
    # Penalty for significantly shorter answers relative to reference
    ref_len = len(clean_ref.split())
    user_len = len(clean_user.split())
    
    if ref_len > 0:
        length_ratio = user_len / ref_len
        # If score is high (> 7.0) but answer is very short (< 40% of ref), apply penalty
        if predicted_score > 7.0 and length_ratio < 0.4:
            penalty = 2.5 * (0.4 - length_ratio) # Graded penalty
            predicted_score -= penalty
            # print(f"  [Calibration] Penalty applied for brevity: -{penalty:.2f}")

    # Clip final score
    predicted_score = max(0.0, min(10.0, predicted_score))
    
    return {
        "score": round(predicted_score, 2),
        "reference_answer": reference_answer,
        "user_answer": user_answer,
        "completeness_ratio": round(user_len/ref_len if ref_len > 0 else 0, 2)
    }
