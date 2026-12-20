"""Text preprocessing, Malaysian slang normalization, and language identification package."""

from src.preprocessing.cleaner import clean_review_base, normalize_elongation
from src.preprocessing.language_id import LanguageResult, detect_language, identify_language
from src.preprocessing.normalizer import (
    ENGLISH_CONTRACTIONS,
    MALAY_SLANG_MAP,
    SENTIMENT_SAFE_STOPWORDS,
    PreprocessedReview,
    expand_english_contractions,
    normalize_for_tfidf,
    preprocess_review,
)

__all__ = [
    "ENGLISH_CONTRACTIONS",
    "MALAY_SLANG_MAP",
    "SENTIMENT_SAFE_STOPWORDS",
    "LanguageResult",
    "PreprocessedReview",
    "clean_review_base",
    "detect_language",
    "expand_english_contractions",
    "identify_language",
    "normalize_elongation",
    "normalize_for_tfidf",
    "preprocess_review",
]
