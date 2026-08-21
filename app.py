"""
Flask Web Application for Spam Email Detection using KNN
Provides real-time web UI and JSON API for email classification and explainability.
"""

import os
import sys
import joblib

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from flask import Flask, render_template, request, jsonify, send_from_directory
from src.knn_explainer import KNNExplainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_PATH = os.path.join(MODELS_DIR, "spam_knn_pipeline.joblib")

app = Flask(__name__)

# Global variables for pipeline and explainer
pipeline_data = None
explainer = None


def load_model_if_needed():
    global pipeline_data, explainer
    if pipeline_data is None and os.path.exists(MODEL_PATH):
        try:
            pipeline_data = joblib.load(MODEL_PATH)
            explainer = KNNExplainer(
                model=pipeline_data['model'],
                vectorizer=pipeline_data['vectorizer'],
                train_texts=pipeline_data['train_texts'],
                train_labels=pipeline_data['train_labels']
            )
            print("[INFO] Model pipeline loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Error loading model pipeline: {e}")


@app.route('/')
def index():
    load_model_if_needed()
    model_ready = explainer is not None
    metrics = pipeline_data.get('metrics', {}) if pipeline_data else {}
    return render_template('index.html', model_ready=model_ready, metrics=metrics)


@app.route('/api/predict', methods=['POST'])
def predict_api():
    load_model_if_needed()
    if explainer is None:
        return jsonify({
            "error": "Model is not trained yet. Please run `python train.py` first."
        }), 400

    data = request.get_json() or {}
    text = data.get('text', '').strip()
    k = int(data.get('k', 5))

    if not text:
        return jsonify({"error": "Please enter or paste email content."}), 400

    explanation = explainer.explain_prediction(text, k=k)
    return jsonify({
        "success": True,
        "data": explanation
    })


@app.route('/api/metrics', methods=['GET'])
def metrics_api():
    load_model_if_needed()
    if not pipeline_data:
        return jsonify({"error": "Model not trained."}), 404
    return jsonify({
        "metrics": pipeline_data.get('metrics', {}),
        "best_k": pipeline_data.get('best_k', 5)
    })


@app.route('/reports/<path:filename>')
def serve_report(filename):
    return send_from_directory(REPORTS_DIR, filename)


if __name__ == '__main__':
    load_model_if_needed()
    print("\n" + "=" * 60)
    print(" [RUNNING] Spam Email Classifier Web App:")
    print(" >> http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=False)
