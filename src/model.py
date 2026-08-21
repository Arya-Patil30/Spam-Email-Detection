"""
K-Nearest Neighbors (KNN) Model Training, Hyperparameter Tuning, and Evaluation
"""

import os
from typing import Dict, List, Tuple, Any
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import seaborn as sns


def train_knn_model(
    X_train,
    y_train,
    k: int = 5,
    metric: str = 'cosine',
    weights: str = 'distance'
) -> KNeighborsClassifier:
    """
    Instantiates and trains a K-Nearest Neighbors classifier.
    
    Args:
        X_train: Sparse TF-IDF feature matrix or dense array.
        y_train: Training labels (0/1 or 'ham'/'spam').
        k: Number of nearest neighbors.
        metric: Distance metric ('cosine' is recommended for text vectors).
        weights: Weighting function for neighbors ('distance' weights closer neighbors higher).
    """
    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric=metric,
        weights=weights,
        algorithm='brute' if metric == 'cosine' else 'auto',
        n_jobs=-1
    )
    knn.fit(X_train, y_train)
    return knn


def tune_k_parameter(
    X_train,
    y_train,
    k_range: range = range(1, 21),
    cv_folds: int = 5,
    metric: str = 'cosine'
) -> Tuple[int, Dict[int, float], Dict[int, float]]:
    """
    Performs Stratified K-Fold Cross Validation over a range of K values
    to find the optimal number of neighbors.
    
    Returns:
        best_k: K with highest mean F1 or Accuracy score.
        f1_scores_dict: Mapping of k -> mean F1 score.
        acc_scores_dict: Mapping of k -> mean Accuracy score.
    """
    print(f"[INFO] Tuning K hyperparameter across range {list(k_range)} with {cv_folds}-Fold CV...")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    f1_scores = {}
    acc_scores = {}
    
    for k in k_range:
        clf = KNeighborsClassifier(
            n_neighbors=k,
            metric=metric,
            weights='distance',
            algorithm='brute' if metric == 'cosine' else 'auto'
        )
        f1_cv = cross_val_score(clf, X_train, y_train, cv=skf, scoring='f1_weighted', n_jobs=-1)
        acc_cv = cross_val_score(clf, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)
        
        f1_scores[k] = float(np.mean(f1_cv))
        acc_scores[k] = float(np.mean(acc_cv))
        print(f"  k = {k:2d} | Mean Accuracy: {acc_scores[k]*100:.2f}% | Mean F1-Score: {f1_scores[k]*100:.2f}%")

    # Select best K based on F1-Score (balances precision and recall on imbalanced datasets)
    best_k = max(f1_scores, key=f1_scores.get)
    print(f"[SUCCESS] Optimal K identified: k={best_k} (F1 = {f1_scores[best_k]*100:.2f}%)")
    
    return best_k, f1_scores, acc_scores


def evaluate_classifier(model: KNeighborsClassifier, X_test, y_test) -> Dict[str, Any]:
    """
    Calculates comprehensive classification metrics on test data.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)'], output_dict=True)
    report_text = classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)'])

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "report_dict": report,
        "report_text": report_text,
        "predictions": y_pred
    }


def plot_k_tuning_curve(f1_scores: Dict[int, float], acc_scores: Dict[int, float], output_path: str):
    """Generates and saves the K-parameter tuning curve plot."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    k_vals = list(f1_scores.keys())
    f1_vals = [f1_scores[k] * 100 for k in k_vals]
    acc_vals = [acc_scores[k] * 100 for k in k_vals]
    best_k = max(f1_scores, key=f1_scores.get)

    plt.figure(figsize=(9, 5), dpi=120)
    plt.plot(k_vals, acc_vals, marker='o', color='#2563eb', linewidth=2, label='Accuracy (%)')
    plt.plot(k_vals, f1_vals, marker='s', color='#10b981', linewidth=2, linestyle='--', label='F1-Score (%)')
    plt.axvline(x=best_k, color='#ef4444', linestyle=':', label=f'Optimal k = {best_k}')
    
    plt.title("KNN Hyperparameter Optimization (K vs Accuracy/F1)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Number of Neighbors (K)", fontsize=11)
    plt.ylabel("Score (%)", fontsize=11)
    plt.xticks(k_vals)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[INFO] K-tuning curve plot saved to {output_path}")


def plot_confusion_matrix_heatmap(cm: np.ndarray, output_path: str):
    """Generates and saves a styled Confusion Matrix heatmap."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.figure(figsize=(6, 5), dpi=120)
    labels = ['Ham (Legit)', 'Spam']
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 14, "fontweight": "bold"}
    )
    
    plt.title("Confusion Matrix (KNN Spam Classifier)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Predicted Label", fontsize=11, fontweight='bold')
    plt.ylabel("True Label", fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[INFO] Confusion matrix plot saved to {output_path}")


def save_pipeline(model: KNeighborsClassifier, vectorizer, metadata: dict, output_path: str):
    """Saves the trained model, vectorizer, and metadata to a serialized file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        'model': model,
        'vectorizer': vectorizer,
        'metadata': metadata
    }
    joblib.dump(payload, output_path)
    print(f"[SUCCESS] Model pipeline successfully saved to: {output_path}")


def load_pipeline(model_path: str) -> dict:
    """Loads the serialized pipeline and components."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Run train.py first.")
    return joblib.load(model_path)
