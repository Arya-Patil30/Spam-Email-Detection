"""
Text Preprocessing and Feature Extraction Pipeline
Handles text normalization, tokenization, stopword removal, stemming, and TF-IDF vectorization.
"""

import re
import string
from typing import List, Optional
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# Initialize stemmer
stemmer = PorterStemmer()

# Fallback basic stopwords if nltk data is not yet downloaded
BASIC_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it',
    "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but',
    'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with',
    'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
    'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren'
}


def _get_stopwords() -> set:
    """Retrieve NLTK stopwords, with silent fallback to standard set if offline."""
    try:
        nltk.download('stopwords', quiet=True)
        return set(stopwords.words('english'))
    except Exception:
        return BASIC_STOPWORDS


STOPWORDS = _get_stopwords()


def clean_text(text: str, apply_stemming: bool = True) -> str:
    """
    Cleans raw email/message text:
    1. Converts to lowercase.
    2. Replaces URLs with special token or removes them.
    3. Normalizes email addresses, phone numbers, currency symbols ($/£/€).
    4. Removes punctuation and numeric noise.
    5. Removes common stopwords.
    6. Applies Porter stemming to reduce words to their base roots.
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Normalize URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' httpaddr ', text)

    # Normalize Email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', ' emailaddr ', text)

    # Normalize currency symbols to keywords
    text = re.sub(r'[\$£€¥]', ' dollar ', text)

    # Normalize numbers (e.g. 1000, 50000 -> number)
    text = re.sub(r'\b\d+\b', ' number ', text)

    # Remove remaining punctuation
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Tokenize by whitespace
    tokens = text.split()

    # Filter stopwords and apply stemming
    processed_tokens = []
    for token in tokens:
        if token not in STOPWORDS and len(token) > 1:
            if apply_stemming:
                processed_tokens.append(stemmer.stem(token))
            else:
                processed_tokens.append(token)

    return " ".join(processed_tokens)


def build_tfidf_vectorizer(
    max_features: Optional[int] = 3000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2
) -> TfidfVectorizer:
    """
    Creates and configures a scikit-learn TfidfVectorizer.
    - sublinear_tf=True applies sublinear scaling (1 + log(tf)) to dampen large word counts.
    - ngram_range=(1, 2) captures unigrams ('prize') and key bigrams ('claim prize', 'urgent action').
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        norm='l2'
    )
