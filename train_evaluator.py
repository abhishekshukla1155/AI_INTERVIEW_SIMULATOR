import os
from src.preprocess import prepare_dataset
from src.model import AnswerEvaluatorModel
from src.predict import predict_answer

def main():
    print("--- Phase 2: Smart Answer Evaluation using LSTM ---")
    
    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return

    # 1. Prepare Dataset
    print("\n[1] Preparing Dataset...")
    labeled_data = prepare_dataset(csv_path)

    # 2. Train Model
    print("\n[2] Training Model...")
    evaluator = AnswerEvaluatorModel(vocab_size=3000, max_len=50)
    # Using small epochs for demonstration. Increase for better convergence.
    evaluator.train(labeled_data, epochs=10, batch_size=32)
    evaluator.save_model()

    # 3. Test Prediction
    print("\n[3] Testing Prediction Function...")
    
    test_cases = [
        {
            "type": "Exact/Perfect",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "Java is a high-level, class-based, object-oriented programming language."
        },
        {
            "type": "Partial",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "Java is a high-level, class-based" # Truncated
        },
        {
            "type": "Incorrect",
            "question": "What is Java?",
            "ref_answer": "Java is a high-level, class-based, object-oriented programming language.",
            "user_answer": "A constructor is a special type of method used to initialize objects."
        }
    ]

    for i, test in enumerate(test_cases):
        print(f"\nTest Case {i+1} ({test['type']}):")
        print(f"Question: {test['question']}")
        print(f"User Answer: {test['user_answer']}")
        result = predict_answer(test['ref_answer'], test['user_answer'])
        if result:
            print(f"Predicted Score (0-10): {result['score']}")

if __name__ == "__main__":
    main()
