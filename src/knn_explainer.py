"""
Explainable KNN Module with Hybrid Domain Calibration
Provides nearest neighbors retrieval, similarity score computation,
spam keyword attribution, and OTP / security heuristic verification.
"""

from typing import List, Dict, Any
import numpy as np
from src.preprocessing import clean_text, detect_domain_heuristics


class KNNExplainer:
    """
    Inspector class to explain KNN predictions by retrieving closest
    training examples and evaluating keyword influences with domain heuristics.
    """

    def __init__(self, model, vectorizer, train_texts: List[str], train_labels: List[str]):
        self.model = model
        self.vectorizer = vectorizer
        self.train_texts = list(train_texts)
        self.train_labels = list(train_labels)
        self.feature_names = np.array(vectorizer.get_feature_names_out())

    def explain_prediction(self, raw_text: str, k: int = 5) -> Dict[str, Any]:
        """
        Explains the classification for a given raw email/message text.
        Combines KNN vector space nearest-neighbor scoring with domain calibration
        for OTPs and phishing detection.
        """
        cleaned = clean_text(raw_text)
        if not cleaned:
            return {
                "prediction": "ham",
                "is_spam": False,
                "confidence_pct": 50.0,
                "spam_probability_pct": 0.0,
                "ham_probability_pct": 100.0,
                "cleaned_text": "",
                "keywords": [],
                "neighbors": [],
                "is_otp_verified": False
            }

        vec = self.vectorizer.transform([cleaned])
        
        # Base KNN model probabilities
        probabilities = self.model.predict_proba(vec)[0]
        # Classes: 0 -> ham, 1 -> spam
        ham_prob = float(probabilities[0])
        spam_prob = float(probabilities[1])

        # Domain heuristic check
        is_legit_otp, is_high_risk_scam = detect_domain_heuristics(raw_text)

        if is_legit_otp:
            # Genuine OTP / Transactional notification
            spam_prob = min(spam_prob * 0.1, 0.05)
            ham_prob = 1.0 - spam_prob
            is_spam = False
        elif is_high_risk_scam:
            # High-confidence scam hook
            spam_prob = max(spam_prob, 0.92)
            ham_prob = 1.0 - spam_prob
            is_spam = True
        else:
            is_spam = bool(spam_prob >= 0.5)

        prediction_label = "spam" if is_spam else "ham"
        confidence = float(max(ham_prob, spam_prob))

        # Query K nearest neighbors
        k = min(k, len(self.train_texts))
        distances, indices = self.model.kneighbors(vec, n_neighbors=k, return_distance=True)
        distances = distances[0]
        indices = indices[0]

        neighbors_data = []
        for dist, idx in zip(distances, indices):
            similarity = max(0.0, 1.0 - float(dist))
            label = self.train_labels[idx]
            original_text = self.train_texts[idx]
            
            neighbors_data.append({
                "index": int(idx),
                "distance": round(float(dist), 4),
                "similarity_pct": round(similarity * 100, 2),
                "label": label,
                "is_spam": label.lower() == 'spam',
                "snippet": original_text[:140] + ("..." if len(original_text) > 140 else "")
            })

        # Extract top keywords from input TF-IDF vector
        vec_array = vec.toarray()[0]
        nonzero_indices = vec_array.nonzero()[0]
        sorted_keyword_indices = nonzero_indices[np.argsort(vec_array[nonzero_indices])[::-1]]

        top_keywords = []
        for kidx in sorted_keyword_indices[:8]:
            word = self.feature_names[kidx]
            # Replace special tokens with human-friendly descriptions
            display_word = word
            if word == 'token_auth_otp':
                display_word = 'OTP / Auth Code'
            elif word == 'token_security_alert':
                display_word = 'Security Warning'
            elif word == 'token_valid_time':
                display_word = 'Validity Expiry'
            elif word == 'token_suspicious_url':
                display_word = 'Suspicious URL'
            elif word == 'token_bank_alert':
                display_word = 'Bank Notification'

            top_keywords.append({
                "word": display_word,
                "raw_token": word,
                "tfidf_weight": round(float(vec_array[kidx]), 4)
            })

        return {
            "prediction": prediction_label,
            "is_spam": is_spam,
            "confidence_pct": round(confidence * 100, 2),
            "spam_probability_pct": round(spam_prob * 100, 2),
            "ham_probability_pct": round(ham_prob * 100, 2),
            "cleaned_text": cleaned,
            "keywords": top_keywords,
            "neighbors": neighbors_data,
            "is_otp_verified": is_legit_otp
        }
