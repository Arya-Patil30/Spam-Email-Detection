# 🛡️ Spam Email Detection using K-Nearest Neighbors (KNN) in Python

An end-to-end Machine Learning project to detect and classify spam emails using the **K-Nearest Neighbors (KNN)** algorithm with **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization, Cosine Similarity distance metrics, hyperparameter optimization, an interactive CLI tool, and a modern Flask Web Application.

---

## 📌 Project Overview & Key Features

- **Text Preprocessing**: Automated text normalization, URL/email/currency tokenization, punctuation removal, stop-word filtering, and Porter stemming.
- **Feature Extraction (TF-IDF)**: Converts raw text into sparse vector representations with sublinear TF scaling and $(1, 2)$ n-grams.
- **KNN Classifier with Cosine Distance**: Text vectors reside in high-dimensional sparse spaces where cosine distance ($1 - \cos(\theta)$) measures directional orientation rather than message length.
- **Hyperparameter Optimization**: Evaluates $k \in [1, 15]$ via 5-Fold Stratified Cross-Validation to select the best $k$ value.
- **Explainability & Nearest Neighbors**: Inspects the exact $k$ training examples closest to any input email, computing similarity percentages and highlighting key spam keywords.
- **Dual Interfaces**:
  - 🖥️ **Command-Line Interface (CLI)**: For batch and interactive terminal testing.
  - 🌐 **Modern Web UI**: Built with Flask, featuring live probability gauges, presets, and nearest neighbor breakdowns.

---

## 🗂️ Project Directory Structure

```
Spam email detection/
├── data/
│   ├── download_data.py          # Automated dataset downloader and starter generator
│   └── emails.csv                # Labeled spam/ham dataset
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # NLP cleaning, tokenization, and TF-IDF pipeline
│   ├── model.py                  # KNN training, tuning, evaluation & plotting
│   └── knn_explainer.py          # Explainability & nearest neighbor inspector
├── models/
│   └── spam_knn_pipeline.joblib  # Serialized trained model & vectorizer
├── reports/
│   ├── confusion_matrix.png      # Confusion Matrix evaluation heatmap
│   └── k_tuning_curve.png        # Optimal K hyperparameter tuning curve
├── templates/
│   └── index.html                # Web interface HTML5 template
├── static/
│   ├── style.css                 # CSS styles & responsive layout
│   └── app.js                    # Dynamic frontend script
├── train.py                      # Training & evaluation pipeline
├── predict.py                    # Standalone CLI prediction tool
├── app.py                        # Flask Web application server
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Train the Model
Run the end-to-end training pipeline:
```bash
python train.py
```
This script will:
1. Load/fetch the dataset.
2. Clean and preprocess email texts.
3. Perform an 80/20 train-test split.
4. Extract TF-IDF features.
5. Run 5-fold cross-validation to find the optimal $k$.
6. Train the final KNN model and evaluate performance on the test set.
7. Save model artifacts to `models/` and visual evaluation plots to `reports/`.

---

## 💻 How to Use

### 1. Command-Line Prediction (CLI)

#### Single Email Prediction:
```bash
python predict.py "CONGRATULATIONS! You have won a $1,000 Walmart Gift Card! Click here to claim."
```

#### Interactive Terminal Prompt:
```bash
python predict.py -i
```
Type any email and press Enter for real-time analysis!

---

### 2. Modern Web Application

Launch the Flask web app:
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🔬 How KNN Works for Text Classification

1. **Vector Space Representation**:
   Each email $d$ is converted into a vector $v = [w_1, w_2, \dots, w_V]$ using TF-IDF weights:
   $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + \text{DF}(t, D)}\right) + 1$$

2. **Cosine Distance Metric**:
   $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$
   $$\text{Cosine Distance}(u, v) = 1 - \text{Cosine Similarity}(u, v)$$

3. **Distance-Weighted Voting**:
   The $k$ closest training emails cast votes weighted by the inverse of their distance:
   $$w_i = \frac{1}{\text{dist}(x, x_i) + \epsilon}$$
   If the weighted spam vote exceeds the threshold, the email is classified as **SPAM**.
