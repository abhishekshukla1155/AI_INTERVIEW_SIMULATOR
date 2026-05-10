import os
import sys
from src.augment_dataset import prepare_augmented_dataset
from src.phase3_model import SemanticEvaluatorModel
from src.phase3_predict import predict_semantic_score

def main():
    # Check for debug mode in arguments
    fast_debug = "--debug" in sys.argv
    print(f"--- Phase 3.8: Optimized Semantic & Logical Evaluator ---")
    if fast_debug:
        print(">>> FAST DEBUG MODE ENABLED (3000 samples, 2 epochs) <<<")
    
    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return

    # 1. Prepare Dataset (includes optimized downsampling)
    labeled_data = prepare_augmented_dataset(csv_path, fast_debug=fast_debug)

    # 2. Train Model (Optimized)
    evaluator = SemanticEvaluatorModel(model_name="distilbert-base-uncased")
    
    # Optimized Config: 6 epochs, batch_size 16, partial freeze
    epochs = 2 if fast_debug else 6
    batch_size = 8 if fast_debug else 16
    
    evaluator.train(
        labeled_data, 
        epochs=epochs, 
        batch_size=batch_size, 
        lr=2e-5, 
        partial_freeze=False
    )
    evaluator.save_model()

    # 3. Verification
    print("\n[3] Verification Test Bench...")
    
    test_cases = [
        {
            "type": "Exact Match",
            "q": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is a high-level, class-based, object-oriented programming language."
        },
        {
            "type": "Role Reversal Trap",
            "q": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "Hardware and software resources manage the operating system."
        },
        {
            "type": "Semantic Partial",
            "q": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "class-based, object-oriented programming language"
        },
        {
            "type": "Antonym Trap",
            "q": "What is an OS?",
            "ref": "An operating system manages hardware and software resources.",
            "user": "An operating system destroys hardware and software resources."
        },
        {
            "type": "Completely Wrong",
            "q": "What is Java?",
            "ref": "Java is a high-level, class-based, object-oriented programming language.",
            "user": "A pointer is a variable that stores the memory address of another variable."
        }
    ]

    print(f"\n{'CASE TYPE':<35} | {'SCORE':<10} | {'TARGET'}")
    print("-" * 65)
    
    targets = {
        "Exact Match": "9.0-10.0",
        "Role Reversal Trap": "0.0-2.0",
        "Semantic Partial": "4.0-7.0",
        "Antonym Trap": "0.0-2.0",
        "Completely Wrong": "0.0-1.0"
    }

    for test in test_cases:
        res = predict_semantic_score(test['q'], test['ref'], test['user'], evaluator=evaluator)
        print(f"{test['type']:<35} | {res['score']:<10} | {targets[test['type']]}")

if __name__ == "__main__":
    main()
