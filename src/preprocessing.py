"""
Enhanced Text Preprocessing and Feature Extraction Pipeline
Handles text normalization, domain-aware tokenization (OTP/2FA vs Spam patterns),
tokenization, stopword removal, stemming, and TF-IDF vectorization.
"""

import re
import string
from typing import List, Optional, Tuple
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


def detect_domain_heuristics(text: str) -> Tuple[bool, bool]:
    """
    Evaluates fast rule-based domain markers:
    - is_legit_otp: True if genuine OTP/2FA verification markers are present without scam hooks.
    - is_high_risk_scam: True if high-confidence scam markers are present.
    """
    lower = text.lower()
    
    # Legit OTP / Auth markers
    otp_patterns = [
        r'\b(otp|one[\s-]time[\s-]password|verification\s+code|security\s+code|auth\s+code|login\s+code|2fa\s+code)\b',
        r'\b(is\s+your\s+(otp|code)|use\s+code\s+\d+|your\s+(login|verification)\s+code\s+is)\b',
        r'\b(valid\s+for\s+\d+\s+(min|minute|minutes|sec|seconds))\b',
        r'\b(do\s+not\s+share\s+(this\s+)?(otp|code|password|secret))\b',
        r'\b(never\s+share\s+your\s+otp)\b'
    ]
    has_otp = any(re.search(pat, lower) for pat in otp_patterns)

    # High-risk scam and bulk marketing/promotional spam hooks
    scam_patterns = [
        r'\b(won\s+(\$|usd|inr|gbp)?\s*[\d,]+|lottery\s+winner|claim\s+(your\s+)?(prize|reward|cash|voucher))\b',
        r'\b(prince\s+[a-z]+|transfer\s+\$[\d,]+\s+million|unclaimed\s+inheritance)\b',
        r'\b(crypto\s+doubl|invest\s+\$\d+\s+earn\s+\$\d+|bitcoin\s+trading\s+bot)\b',
        r'\b(account\s+(has\s+been\s+|is\s+|was\s+)?(suspended|limited|locked|restricted|compromised|disabled|terminated))\b',
        r'\b(action\s+required|verify\s+(your\s+)?(identity|account|password|card|details))\b',
        r'\b(call\s+1-800[0-9\-]+\s+microsoft\s+support)\b',
        r'\b(sponsor\s+this\s+newsletter|together\s+with\s+[a-z]+|from\s+our\s+partner|author\s+payment\s+program)\b',
        r'\b(unsubscribe\s+from\s+all\s+email|manage\s+your\s+preferences.*unsubscribe)\b',
        r'https?://(?:[0-9]{1,3}\.){3}[0-9]{1,3}',
        r'https?://\S+\.(?:xyz|top|work|click|loan|gq|cf|tk)\b'
    ]
    has_scam = any(re.search(pat, lower) for pat in scam_patterns)

    return (has_otp and not has_scam), has_scam


def clean_text(text: str, apply_stemming: bool = True) -> str:
    """
    Enhanced text cleaner with domain-aware pattern normalization:
    1. Preserves and normalizes OTP / 2FA tokens (`token_auth_otp`, `token_security_alert`).
    2. Identifies suspicious phishing URLs vs clean URLs.
    3. Normalizes email addresses, currency symbols, and numeric tokens.
    4. Applies stopword filtering and Porter stemming.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # 1. Normalize Domain-Aware OTP & Security Tokens
    text = re.sub(r'\b(one[\s-]time[\s-]password|verification\s+code|security\s+code|auth\s+code|login\s+code|2fa\s+code|confirmation\s+code)\b', ' token_auth_otp ', text)
    text = re.sub(r'\b(otp)\b', ' token_auth_otp ', text)
    text = re.sub(r'\b(valid\s+for\s+\d+\s+(min|minute|minutes|sec|seconds))\b', ' token_valid_time ', text)
    text = re.sub(r'\b(do\s+not\s+share|never\s+share\s+your\s+otp|keep\s+it\s+confidential)\b', ' token_security_alert ', text)
    text = re.sub(r'\b(bank\s+alert|debited\s+by|credited\s+with|transaction\s+of)\b', ' token_bank_alert ', text)

    # 2. Normalize Phishing & Suspicious URLs vs Regular URLs
    text = re.sub(r'https?://(?:[0-9]{1,3}\.){3}[0-9]{1,3}\S*', ' token_suspicious_url ', text)
    text = re.sub(r'https?://\S+\.(?:xyz|top|work|click|loan|gq|cf|tk)\S*', ' token_suspicious_url ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' httpaddr ', text)

    # 3. Normalize Email addresses & Currencies
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', ' emailaddr ', text)
    text = re.sub(r'[\$£€¥]', ' dollar ', text)

    # 4. Normalize Numbers (excluding already tokenized terms)
    text = re.sub(r'\b\d{4,8}\b', ' authdigit ', text)
    text = re.sub(r'\b\d+\b', ' number ', text)

    # 5. Remove punctuation and clean whitespace
    text = re.sub(r'[^a-zA-Z_\s]', ' ', text)

    tokens = text.split()

    processed_tokens = []
    for token in tokens:
        if token.startswith('token_'):
            # Keep special domain tokens intact without stemming
            processed_tokens.append(token)
        elif token not in STOPWORDS and len(token) > 1:
            if apply_stemming:
                processed_tokens.append(stemmer.stem(token))
            else:
                processed_tokens.append(token)

    return " ".join(processed_tokens)


def build_tfidf_vectorizer(
    max_features: Optional[int] = 5000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2
) -> TfidfVectorizer:
    """Configures high-precision TF-IDF Vectorizer with n-grams."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        norm='l2'
    )
