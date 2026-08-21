"""
Main Training Pipeline for Spam Email Detection using KNN
Executes data preprocessing, TF-IDF vectorization, K-hyperparameter tuning,
model evaluation, report visualization, and pipeline serialization.
"""

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

from data.download_data import load_or_download_dataset
from src.preprocessing import clean_text, build_tfidf_vectorizer
from src.model import (
    train_knn_model,
    tune_k_parameter,
    evaluate_classifier,
    plot_k_tuning_curve,
    plot_confusion_matrix_heatmap,
    save_pipeline
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_PATH = os.path.join(MODELS_DIR, "spam_knn_pipeline.joblib")


def main():
    print("=" * 65)
    print("      SPAM EMAIL DETECTION - KNN TRAINING PIPELINE")
    print("=" * 65)

    # 1. Load / Download Dataset
    print("\n[STEP 1/6] Loading Dataset...")
    df = load_or_download_dataset()
    
    # 2. Text Preprocessing
    print("\n[STEP 2/6] Preprocessing and Cleaning Text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    # Map labels: ham -> 0, spam -> 1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    # Drop any edge cases where cleaned text ended up empty
    valid_mask = df['cleaned_text'].str.strip() != ""
    df = df[valid_mask].reset_index(drop=True)
    print(f"[INFO] Processed {len(df)} non-empty samples.")

    # 3. Train-Test Split (80% Train, 20% Test)
    print("\n[STEP 3/6] Splitting Dataset (80% Train / 20% Test)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['cleaned_text'],
        df['label_num'],
        test_size=0.20,
        random_state=42,
        stratify=df['label_num']
    )
    # Also keep matching raw original texts for explainability
    train_indices = X_train_raw.index
    raw_train_texts = df.loc[train_indices, 'text'].values
    raw_train_labels = df.loc[train_indices, 'label'].values

    print(f"[INFO] Training samples: {len(X_train_raw)} (Spam: {(y_train == 1).sum()}, Ham: {(y_train == 0).sum()})")
    print(f"[INFO] Testing samples:  {len(X_test_raw)} (Spam: {(y_test == 1).sum()}, Ham: {(y_test == 0).sum()})")

    # 4. TF-IDF Feature Extraction
    print("\n[STEP 4/6] Transforming Text via TF-IDF Vectorizer...")
    vectorizer = build_tfidf_vectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)
    print(f"[INFO] Feature matrix shape: {X_train_vec.shape} ({X_train_vec.shape[1]} vocabulary terms)")

    # 5. Hyperparameter Tuning for Optimal K
    print("\n[STEP 5/6] Hyperparameter Tuning for Optimal K...")
    k_range = range(1, 16)
    best_k, f1_scores, acc_scores = tune_k_parameter(
        X_train=X_train_vec,
        y_train=y_train,
        k_range=k_range,
        cv_folds=5,
        metric='cosine'
    )

    # Plot and save tuning curve
    k_curve_path = os.path.join(REPORTS_DIR, "k_tuning_curve.png")
    plot_k_tuning_curve(f1_scores, acc_scores, k_curve_path)

    # 6. Train Final KNN Model with Optimal K & Cosine Metric
    print(f"\n[STEP 6/6] Training Final KNN Model with optimal k={best_k}...")
    final_knn = train_knn_model(
        X_train=X_train_vec,
        y_train=y_train,
        k=best_k,
        metric='cosine',
        weights='distance'
    )

    # Evaluate on Test Set
    metrics = evaluate_classifier(final_knn, X_test_vec, y_test)
    
    print("\n" + "=" * 65)
    print("                    EVALUATION RESULTS")
    print("=" * 65)
    print(f"  * Test Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"  * Precision (Spam): {metrics['precision'] * 100:.2f}%")
    print(f"  * Recall (Spam):    {metrics['recall'] * 100:.2f}%")
    print(f"  * F1-Score (Spam):  {metrics['f1_score'] * 100:.2f}%")
    print("\nDetailed Classification Report:")
    print(metrics['report_text'])

    # Plot confusion matrix
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plot_confusion_matrix_heatmap(metrics['confusion_matrix'], cm_path)

    # Save complete Pipeline
    pipeline_data = {
        'model': final_knn,
        'vectorizer': vectorizer,
        'train_texts': raw_train_texts,
        'train_labels': raw_train_labels,
        'best_k': best_k,
        'metrics': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1_score': float(metrics['f1_score']),
            'best_k': int(best_k)
        }
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    import joblib
    joblib.dump(pipeline_data, MODEL_PATH)
    print(f"\n[SUCCESS] Model pipeline saved to: {MODEL_PATH}")
    print("\nNext Steps:")
    print("1. Test in CLI:    python predict.py \"Congratulations! You won a cash prize.\"")
    print("2. Launch Web App: python app.py")


if __name__ == "__main__":
    main()
