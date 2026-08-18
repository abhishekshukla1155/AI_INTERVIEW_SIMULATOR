import torch
from src.augment_dataset import clean_text, to_structured_format
from src.phase3_model import SemanticEvaluatorModel

def is_reversal(reference, user):
    """
    Detect subject-object reversal using token overlap at start and end.
    """
    ref = clean_text(reference)
    usr = clean_text(user)

    ref_words = ref.split()
    usr_words = usr.split()

    if len(ref_words) < 3 or len(usr_words) < 3:
        return False

    # Extract start and end token sets (window of 3)
    ref_start = set(ref_words[:3])
    ref_end   = set(ref_words[-3:])

    usr_start = set(usr_words[:3])
    usr_end   = set(usr_words[-3:])

    # Check if subject/object tokens are swapped
    start_match = len(ref_start & usr_end) > 0
    end_match   = len(ref_end & usr_start) > 0

    return start_match and end_match

def predict_semantic_score(question, reference_answer, user_answer, evaluator=None, model_dir="saved_model_phase3"):
    """
    Predicts the semantic similarity and logical correctness score (0-10).
    Includes structured formatting and rule-based patches.
    """
    if evaluator is None:
        evaluator = SemanticEvaluatorModel()
        try:
            evaluator.load_model(model_dir)
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

    # Clean and Format
    clean_q = clean_text(question)
    structured_ref = to_structured_format(clean_text(reference_answer))
    structured_user = to_structured_format(clean_text(user_answer))

    # Cross-Encoder Input
    text_a = f"Question: {clean_q} Reference: {structured_ref}"
    text_b = f"User: {structured_user}"
    
    encoding = evaluator.tokenizer(
        text_a, text_b,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    encoding = {k: v.to(evaluator.device) for k, v in encoding.items()}
    encoding.pop("token_type_ids", None)

    # Inference
    evaluator.model.eval()
    with torch.no_grad():
        outputs = evaluator.model(**encoding)
        # Apply Sigmoid and Scale to 0-10
        score = torch.sigmoid(outputs.logits.squeeze(-1)).item() * 10.0
        
    # --- Rule-Based Patches (Fix 7) ---
    
    # 1. Reversal Detection
    if is_reversal(reference_answer, user_answer):
        score *= 0.15
        
    # 2. Length Ratio Calibration
    ref_len = len(clean_text(reference_answer).split())
    user_len = len(clean_text(user_answer).split())
    length_ratio = user_len / max(1, ref_len)
    
    if score > 7 and length_ratio < 0.5:
        score -= 2

    # 3. Keyword Negation (Optional but good)
    neg_keywords = {'not', 'never', 'no', 'cannot', 'false'}
    user_words = set(clean_text(user_answer).split())
    if any(k in user_words for k in neg_keywords):
        score *= 0.7

    score = max(0.0, min(10.0, score))
    
    return {
        "score": round(score, 2),
        "reference_answer": reference_answer,
        "user_answer": user_answer,
        "completeness_ratio": round(length_ratio, 2)
    }
