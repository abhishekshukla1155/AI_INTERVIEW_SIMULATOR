import os
from src.augment_dataset import prepare_augmented_dataset
from src.phase3_model import SemanticEvaluatorModel
from src.phase3_predict import predict_semantic_score

def main():
    print("--- Phase 3.7: Logical Correctness & Semantic Evaluator (Fixes Applied) ---")
    
    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return

    # 1. Prepare Dataset
    print("\n[1] Preparing Augmented Dataset with Semantic Partials & Role Reversals...")
    labeled_data = prepare_augmented_dataset(csv_path)

    # 2. Train Model
    print("\n[2] Training Transformer Model with Sorted Ranking Loss & Logical Penalty...")
    evaluator = SemanticEvaluatorModel(model_name="distilbert-base-uncased")
    
    # Sigmoid + Sorted Ranking Loss + Logical Penalty
    evaluator.train(labeled_data, epochs=8, batch_size=8, lr=2e-5)
    evaluator.save_model()

    # 3. Test Prediction
    print("\n[3] Verifying Results with Test Cases...")
    
    test_cases = [
        {
            "type": "Exact Match",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is a high-level, class-based, object-oriented programming language."
        },
        {
            "type": "Semantic Paraphrase",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "It is an object-oriented, class-based coding language that is high-level."
        },
        {
            "type": "Semantic Partial (Meaningful Fragment)",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "object-oriented programming language" 
        },
        {
            "type": "Role Reversal Trap",
            "question": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "Hardware and software resources manage the operating system."
        },
        {
            "type": "Keyword Trap (Antonym)",
            "question": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "An operating system destroys hardware and software resources."
        },
        {
            "type": "Completely Incorrect",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "A constructor is a method that initializes a database connection."
        }
    ]

    print(f"\n{'CASE TYPE':<40} | {'SCORE':<10} | {'EXPECTED'}")
    print("-" * 75)
    
    targets = {
        "Exact Match": "9.0-10.0",
        "Semantic Paraphrase": "8.0-9.0",
        "Semantic Partial (Meaningful Fragment)": "4.0-7.0",
        "Role Reversal Trap": "0.0-2.0",
        "Keyword Trap (Antonym)": "0.0-2.0",
        "Completely Incorrect": "0.0-1.0"
    }

    for test in test_cases:
        result = predict_semantic_score(test['question'], test['ref'], test['user'], evaluator=evaluator)
        score = result['score']
        print(f"{test['type']:<40} | {score:<10} | {targets[test['type']]}")

if __name__ == "__main__":
    main()
