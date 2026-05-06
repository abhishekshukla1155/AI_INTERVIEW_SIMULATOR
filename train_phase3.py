"""
train_phase3.py — Phase 3.6 Training Entry Point

Hyperparameter rationale:
  epochs=6     : More epochs to allow the contrastive margin loss to converge
  batch_size=16: Larger batches = more margin pairs per gradient step (critical for
                 contrastive learning to work well)
  lr=2e-5      : Standard for fine-tuning BERT-family models
  weight_decay=0.01 : Regularization to prevent overfitting on synthetic labels
  margin_loss_weight=0.4 : 40% contrastive + 60% regression
"""

import os
from src.augment_dataset import prepare_augmented_dataset
from src.phase3_model    import SemanticEvaluatorModel
from src.phase3_predict  import predict_semantic_score


def run_test_suite(evaluator):
    """Comprehensive semantic test suite covering all error modes."""
    print("\n" + "=" * 65)
    print("  SEMANTIC EVALUATION TEST SUITE")
    print("=" * 65)

    test_cases = [
        # ── TIER 1: Should score 9–10 ─────────────────────────────────
        {
            "tier": "✅ Exact Match   (target: 9–10)",
            "question": "What is Java?",
            "ref":  "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is a high-level, class-based, object-oriented programming language.",
        },
        {
            "tier": "✅ Paraphrase    (target: 8–10)",
            "question": "What is Java?",
            "ref":  "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is an object-oriented, class-based coding language that is high-level.",
        },
        {
            "tier": "✅ Synonym Sub   (target: 8–10)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "An operating system controls hardware and software resources.",
        },
        # ── TIER 2: Should score 4–7 ──────────────────────────────────
        {
            "tier": "⚠️  Partial      (target: 4–7)",
            "question": "What is Java?",
            "ref":  "Java is a high-level, class-based, object-oriented programming language.",
            "user": "Java is an object-oriented language.",
        },
        {
            "tier": "⚠️  Partial      (target: 4–7)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "An operating system manages resources.",
        },
        # ── TIER 3: Should score 1–3 ──────────────────────────────────
        {
            "tier": "❌ Keyword Trap  (target: 1–3)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "An operating system is a hardware manager that builds software.",
        },
        {
            "tier": "❌ Negation Trap (target: 1–3)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "An operating system does not manage hardware and software resources.",
        },
        {
            "tier": "❌ Role Reversal (target: 0–3)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "Hardware and software resources manage the operating system.",
        },
        {
            "tier": "❌ Semantic Flip (target: 1–3)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "An operating system ignores hardware and software resources.",
        },
        # ── TIER 4: Should score 0–2 ──────────────────────────────────
        {
            "tier": "🚫 Wrong Answer  (target: 0–2)",
            "question": "What is Java?",
            "ref":  "Java is a high-level, class-based, object-oriented programming language.",
            "user": "A constructor is a special method used to initialize objects.",
        },
        {
            "tier": "🚫 Off-topic     (target: 0–2)",
            "question": "What does an OS do?",
            "ref":  "An operating system manages hardware and software resources.",
            "user": "Python is an interpreted, dynamically-typed programming language.",
        },
    ]

    results = []
    for i, tc in enumerate(test_cases):
        result = predict_semantic_score(
            tc["question"], tc["ref"], tc["user"], evaluator=evaluator
        )
        score = result["score"] if result else "ERROR"
        results.append((tc["tier"], score))

    print(f"\n{'Test Case':<45} {'Score':>6}")
    print("-" * 55)
    for tier, score in results:
        bar = "█" * int(float(score) if isinstance(score, (int, float)) else 0)
        print(f"{tier:<45} {score:>5.1f}  {bar}")

    print("=" * 65)
    return results


def main():
    print("=" * 65)
    print("  Phase 3.6 — Semantic Answer Evaluation (Transformer)")
    print("=" * 65)

    csv_path = "interview_questions.csv"
    if not os.path.exists(csv_path):
        print(f"ERROR: Dataset not found at '{csv_path}'")
        return

    # ── 1. Prepare Dataset ────────────────────────────────────────────
    print("\n[1] Building augmented dataset...")
    labeled_data = prepare_augmented_dataset(csv_path)

    # ── 2. Train ──────────────────────────────────────────────────────
    print("\n[2] Training Transformer model...")
    evaluator = SemanticEvaluatorModel(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    evaluator.train(
        labeled_data,
        epochs=7,
        batch_size=16,
        lr=2e-5,
        weight_decay=0.01,
        margin_loss_weight=0.5,
    )
    evaluator.save_model("saved_model_phase3")

    # ── 3. Evaluate ───────────────────────────────────────────────────
    print("\n[3] Running semantic test suite...")
    run_test_suite(evaluator)


if __name__ == "__main__":
    main()
