"""
CLI Prediction Tool for Spam Email Detection using KNN
Classifies email text as Spam or Ham with confidence score and nearest neighbors breakdown.
"""

import os
import sys
import argparse
import joblib

# Set UTF-8 encoding for Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from src.knn_explainer import KNNExplainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_knn_pipeline.joblib")


def get_pipeline():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Trained model pipeline not found at: {MODEL_PATH}")
        print("[INFO] Please train the model first by running: python train.py")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def display_result(explanation: dict, raw_text: str):
    is_spam = explanation['is_spam']
    verdict = "[SPAM]" if is_spam else "[HAM / NOT SPAM]"
    conf = explanation['confidence_pct']
    spam_prob = explanation['spam_probability_pct']
    ham_prob = explanation['ham_probability_pct']

    print("\n" + "=" * 65)
    print(f"  PREDICTION RESULT: {verdict}")
    print("=" * 65)
    print(f"  * Confidence:        {conf:.1f}%")
    print(f"  * Spam Probability:  {spam_prob:.1f}%")
    print(f"  * Ham Probability:   {ham_prob:.1f}%")
    
    if explanation['keywords']:
        print("\n  Top Informative Terms Identified:")
        for kw in explanation['keywords'][:5]:
            print(f"    - '{kw['word']}' (TF-IDF: {kw['tfidf_weight']:.3f})")

    if explanation['neighbors']:
        print(f"\n  Top {len(explanation['neighbors'])} Nearest Training Neighbors:")
        for i, n in enumerate(explanation['neighbors'], 1):
            tag = "SPAM" if n['is_spam'] else "HAM "
            # Clean non-ascii if necessary
            snippet = n['snippet'].encode('ascii', errors='replace').decode('ascii')
            print(f"    [{i}] [{tag}] Similarity: {n['similarity_pct']:.1f}% | \"{snippet}\"")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Classify email as Spam or Ham using trained KNN.")
    parser.add_argument("text", nargs="*", type=str, help="Email text string to classify")
    parser.add_argument("--k", type=int, default=5, help="Number of nearest neighbors to inspect")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch interactive prompt loop")
    
    args = parser.parse_args()

    pipeline_data = get_pipeline()
    explainer = KNNExplainer(
        model=pipeline_data['model'],
        vectorizer=pipeline_data['vectorizer'],
        train_texts=pipeline_data['train_texts'],
        train_labels=pipeline_data['train_labels']
    )

    full_text = " ".join(args.text).strip() if args.text else ""

    if args.interactive or not full_text:
        print("=" * 65)
        print("    Spam Email Classifier (KNN) - Interactive CLI")
        print("    Type your email text below. Enter 'exit' or 'q' to quit.")
        print("=" * 65)
        
        while True:
            try:
                user_input = input("\nEnter email content > ").strip()
                if user_input.lower() in ('exit', 'q', 'quit'):
                    print("Exiting. Goodbye!")
                    break
                if not user_input:
                    continue
                result = explainer.explain_prediction(user_input, k=args.k)
                display_result(result, user_input)
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
    else:
        result = explainer.explain_prediction(full_text, k=args.k)
        display_result(result, full_text)


if __name__ == "__main__":
    main()
