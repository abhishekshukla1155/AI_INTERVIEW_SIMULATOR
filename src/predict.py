import torch
from src.preprocess import clean_text
from src.model import AnswerEvaluatorModel

def predict_answer(reference_answer, user_answer, model_dir="saved_model"):
    """
    Takes a reference answer and a user answer, cleans them,
    vectorizes them using the Tokenizer, and predicts the score (0-10).
    """
    evaluator = AnswerEvaluatorModel()
    try:
        evaluator.load_model(model_dir)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    # Clean text
    clean_ref = clean_text(reference_answer)
    clean_user = clean_text(user_answer)

    # Tokenize
    ref_seq = evaluator.tokenizer.texts_to_sequences([clean_ref])
    user_seq = evaluator.tokenizer.texts_to_sequences([clean_user])

    # Convert to tensors
    ref_tensor = torch.tensor(ref_seq, dtype=torch.long).to(evaluator.device)
    user_tensor = torch.tensor(user_seq, dtype=torch.long).to(evaluator.device)

    # Predict
    with torch.no_grad():
        score_tensor = evaluator.model(ref_tensor, user_tensor)
        predicted_score = score_tensor.item() * 10.0 # Scale back to [0, 10]
        
    # Clip score between 0 and 10 just in case
    predicted_score = max(0.0, min(10.0, predicted_score))
    
    # Confidence can be loosely estimated; in regression it's not a probability.
    # We'll just return a placeholder nominal confidence or calculate based on the score bounds.
    confidence = "N/A for Regression"
    
    return {
        "score": round(predicted_score, 2),
        "confidence": confidence,
        "reference_answer": reference_answer,
        "user_answer": user_answer
    }
