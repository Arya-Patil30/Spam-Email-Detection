"""
CLI Prediction Tool for Spam Email Detection using KNN
Classifies email text as Spam or Ham with confidence score and nearest neighbors breakdown.
Supports:
1. Direct text arguments: python predict.py "Your email content"
2. Reading from files (.txt or .eml): python predict.py --file my_email.txt
3. Interactive terminal loop: python predict.py -i
4. Stdin piping: Get-Content email.txt | python predict.py
"""

import os
import sys
import argparse
import email
from email import policy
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
    """Loads the trained model pipeline from disk."""
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Trained model pipeline not found at: {MODEL_PATH}")
        print("[INFO] Please train the model first by running: python train.py")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def extract_text_from_file(file_path: str) -> str:
    """
    Reads an email from a .txt or .eml file.
    Extracts Subject + Body if it's an .eml email file.
    """
    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        sys.exit(1)

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # If .eml file, parse email headers and body
        if file_path.lower().endswith('.eml'):
            msg = email.message_from_string(content, policy=policy.default)
            subject = msg.get('Subject', '')
            body = msg.get_body(preferencelist=('plain', 'html'))
            body_text = body.get_content() if body else ''
            full_email = f"Subject: {subject}\n{body_text}".strip()
            return full_email

        return content.strip()
    except Exception as e:
        print(f"[ERROR] Failed to read email file '{file_path}': {e}")
        sys.exit(1)


def display_result(explanation: dict, raw_text: str):
    is_spam = explanation['is_spam']
    verdict = "[SPAM]" if is_spam else "[HAM / NOT SPAM]"
    conf = explanation['confidence_pct']
    spam_prob = explanation['spam_probability_pct']
    ham_prob = explanation['ham_probability_pct']

    print("\n" + "=" * 65)
    print(f"  PREDICTION RESULT: {verdict}")
    print("=" * 65)
    print(f"  * Verdict:           {verdict}")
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
            snippet = n['snippet'].encode('ascii', errors='replace').decode('ascii')
            print(f"    [{i}] [{tag}] Similarity: {n['similarity_pct']:.1f}% | \"{snippet}\"")
    print("=" * 65 + "\n")


def predict_email(email_text: str, k: int = 5) -> dict:
    """
    Programmatic helper function to predict an email directly in Python code.
    Usage:
        from predict import predict_email
        result = predict_email("Hi, are we meeting today?")
        print(result['is_spam'], result['spam_probability_pct'])
    """
    pipeline_data = get_pipeline()
    explainer = KNNExplainer(
        model=pipeline_data['model'],
        vectorizer=pipeline_data['vectorizer'],
        train_texts=pipeline_data['train_texts'],
        train_labels=pipeline_data['train_labels']
    )
    return explainer.explain_prediction(email_text, k=k)


def main():
    parser = argparse.ArgumentParser(description="Classify email as Spam or Ham using trained KNN.")
    parser.add_argument("text", nargs="*", type=str, help="Email text string to classify")
    parser.add_argument("-f", "--file", type=str, help="Path to email file (.txt or .eml) to classify")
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

    # 1. If file input is provided
    if args.file:
        email_content = extract_text_from_file(args.file)
        if not email_content:
            print(f"[ERROR] Email file '{args.file}' is empty.")
            sys.exit(1)
        print(f"[INFO] Loaded email from: {args.file} ({len(email_content)} characters)")
        result = explainer.explain_prediction(email_content, k=args.k)
        display_result(result, email_content)
        return

    full_text = " ".join(args.text).strip() if args.text else ""

    # 2. If stdin has piped data and no args
    if not full_text and not sys.stdin.isatty():
        try:
            stdin_content = sys.stdin.read().strip()
            if stdin_content:
                result = explainer.explain_prediction(stdin_content, k=args.k)
                display_result(result, stdin_content)
                return
        except Exception:
            pass

    # 3. Interactive prompt mode
    if args.interactive or not full_text:
        print("=" * 65)
        print("    Spam Email Classifier (KNN) - Interactive CLI")
        print("    Type or paste your email text below.")
        print("    Enter 'exit' or 'q' to quit.")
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
        # 4. Direct argument text
        result = explainer.explain_prediction(full_text, k=args.k)
        display_result(result, full_text)


if __name__ == "__main__":
    main()
