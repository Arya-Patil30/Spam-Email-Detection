"""
Explainable KNN Module
Provides nearest neighbors retrieval, similarity score computation,
and spam keyword attribution for input emails.
"""

from typing import List, Dict, Any
import numpy as np
from src.preprocessing import clean_text


class KNNExplainer:
    """
    Inspector class to explain KNN predictions by retrieving the closest
    training examples and evaluating keyword influences.
    """

    def __init__(self, model, vectorizer, train_texts: List[str], train_labels: List[str]):
        self.model = model
        self.vectorizer = vectorizer
        self.train_texts = list(train_texts)
        self.train_labels = list(train_labels)
        self.feature_names = np.array(vectorizer.get_feature_names_out())

    def explain_prediction(self, raw_text: str, k: int = 5) -> Dict[str, Any]:
        """
        Explains the KNN classification for a given raw email text.
        """
        cleaned = clean_text(raw_text)
        if not cleaned:
            return {
                "prediction": "ham",
                "is_spam": False,
                "confidence": 0.5,
                "spam_probability": 0.0,
                "ham_probability": 1.0,
                "cleaned_text": "",
                "keywords": [],
                "neighbors": []
            }

        vec = self.vectorizer.transform([cleaned])
        
        # Get probabilities
        probabilities = self.model.predict_proba(vec)[0]
        # Classes are [0, 1] -> [ham, spam]
        ham_prob = float(probabilities[0])
        spam_prob = float(probabilities[1])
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
            # For cosine distance, similarity is 1 - distance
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
            top_keywords.append({
                "word": self.feature_names[kidx],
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
            "neighbors": neighbors_data
        }
