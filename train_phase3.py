import os
from src.preprocess import prepare_dataset
from src.phase3_model import SemanticEvaluatorModel
from src.phase3_predict import predict_semantic_score

def main():
    print("--- Phase 3: Semantic Answer Evaluation using Transformers ---")
    
    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return

    # 1. Prepare Dataset
    print("\n[1] Preparing Dataset...")
    # Reusing the dynamic dataset generation from Phase 2
    labeled_data = prepare_dataset(csv_path)

    # 2. Train Model
    print("\n[2] Training Transformer Model...")
    # Using distilbert for speed and performance
    evaluator = SemanticEvaluatorModel(model_name="distilbert-base-uncased")
    # Training for 2 epochs for demonstration.
    # Transformers converge much faster but take longer per epoch than LSTMs.
    evaluator.train(labeled_data, epochs=2, batch_size=8, lr=3e-5)
    evaluator.save_model()

    # 3. Test Prediction
    print("\n[3] Testing Semantic Prediction Function...")
    
    test_cases = [
        {
            "type": "Exact Match",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "Java is a high-level, class-based, object-oriented programming language."
        },
        {
            "type": "Semantic Paraphrase",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "It is an object-oriented, class-based coding language that is high-level."
        },
        {
            "type": "Partial Concept",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "Java is an object-oriented language." 
        },
        {
            "type": "Incorrect (Keyword Trick)",
            "question": "What is an OS?",
            "ref_answer": "An operating system manages hardware and software resources.",
            "user_answer": "An operating system is a hardware manager that builds software."
        },
        {
            "type": "Completely Incorrect",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "A constructor is a special type of method used to initialize objects."
        }
    ]

    for i, test in enumerate(test_cases):
        print(f"\nTest Case {i+1} ({test['type']}):")
        print(f"Question: {test['question']}")
        print(f"Reference: {test['ref_answer']}")
        print(f"User Answer: {test['user_answer']}")
        result = predict_semantic_score(test['question'], test['ref_answer'], test['user_answer'])
        if result:
            print(f"Predicted Score (0-10): {result['score']}")

if __name__ == "__main__":
    main()
