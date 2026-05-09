import os
from src.augment_dataset import prepare_augmented_dataset
from src.phase3_model import SemanticEvaluatorModel
from src.phase3_predict import predict_semantic_score

def main():
    print("--- Phase 3.7: Logical Correctness & Completeness Evaluation ---")
    
    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return

    # 1. Prepare Dataset
    print("\n[1] Preparing Augmented Dataset with Role Reversals & Antonyms...")
    labeled_data = prepare_augmented_dataset(csv_path)

    # 2. Train Model
    print("\n[2] Training Transformer Model with Ranking Loss & Logical Penalty...")
    evaluator = SemanticEvaluatorModel(model_name="distilbert-base-uncased")
    
    # Increase epochs for logical convergence
    evaluator.train(labeled_data, epochs=8, batch_size=8, lr=2e-5)
    evaluator.save_model()

    # 3. Test Prediction
    print("\n[3] Verifying Logical & Semantic Behavior...")
    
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
            "type": "Partial Answer (Incomplete)",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is an object-oriented language." 
        },
        {
            "type": "Keyword Trap (Opposite Meaning)",
            "question": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "An operating system destroys hardware and software resources."
        },
        {
            "type": "Role Reversal Trap",
            "question": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "Hardware and software resources manage the operating system."
        },
        {
            "type": "Completely Incorrect",
            "question": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "A constructor is used to destroy objects."
        }
    ]

    print(f"\n{'CASE TYPE':<30} | {'PREDICTED':<10} | {'TARGET':<10}")
    print("-" * 55)
    
    targets = {
        "Exact Match": "9.5-10.0",
        "Semantic Paraphrase": "8.0-9.5",
        "Partial Answer (Incomplete)": "4.0-7.0",
        "Keyword Trap (Opposite Meaning)": "0.0-3.0",
        "Role Reversal Trap": "0.0-2.0",
        "Completely Incorrect": "0.0-2.0"
    }

    for test in test_cases:
        result = predict_semantic_score(test['question'], test['ref'], test['user'], evaluator=evaluator)
        score = result['score']
        target = targets[test['type']]
        print(f"{test['type']:<30} | {score:<10} | {target:<10}")

if __name__ == "__main__":
    main()
