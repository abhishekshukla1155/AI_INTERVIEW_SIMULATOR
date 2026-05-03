import torch
from src.preprocess import clean_text
from src.phase3_model import SemanticEvaluatorModel

def predict_semantic_score(question, reference_answer, user_answer, model_dir="saved_model_phase3"):
    """
    Predicts the semantic similarity score (0-10) using the fine-tuned Transformer.
    """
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

    # Format input exactly as during training
    text_a = f"Question: {clean_q} Reference: {clean_ref}"
    text_b = f"User: {clean_user}"
    
    encoding = evaluator.tokenizer(
        text_a,
        text_b,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(evaluator.device)
    attention_mask = encoding['attention_mask'].to(evaluator.device)

    # Predict
    with torch.no_grad():
        outputs = evaluator.model(input_ids=input_ids, attention_mask=attention_mask)
        # Apply Sigmoid and scale to 0-10
        score_tensor = evaluator.sigmoid(outputs.logits.squeeze(-1))
        predicted_score = score_tensor.item() * 10.0
        
    # Clip score between 0 and 10 just in case
    predicted_score = max(0.0, min(10.0, predicted_score))
    
    return {
        "score": round(predicted_score, 2),
        "confidence": "N/A for Regression",
        "reference_answer": reference_answer,
        "user_answer": user_answer
    }
