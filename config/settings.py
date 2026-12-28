"""Centralized project configuration for ReviewSense AI.

Defines core project metadata, supported languages, and standard directory paths.
"""

from pathlib import Path

# Project metadata
PROJECT_NAME = "ReviewSense AI"
PROJECT_VERSION = "1.0.0"
PROJECT_DESCRIPTION = (
    "Bilingual (English and Bahasa Melayu) restaurant review analysis system using NLP."
)
SUPPORTED_LANGUAGES = ("en", "ms", "mixed")

# Canonical NLP label definitions
SENTIMENT_TO_ID: dict[str, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
ID_TO_SENTIMENT: dict[int, str] = {v: k for k, v in SENTIMENT_TO_ID.items()}

ASPECT_CATEGORIES: tuple[str, ...] = ("food", "service", "price", "ambiance")
ASPECT_COLUMNS: tuple[str, ...] = (
    "aspect_food",
    "aspect_service",
    "aspect_price",
    "aspect_ambiance",
)

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
VALID_ASPECT_SOURCES: tuple[str, ...] = ("human_annotated", "lexicon_weak")

UNIFIED_DATASET_COLUMNS: tuple[str, ...] = (
    "review_id",
    "text",
    "language",
    "sentiment",
    "sentiment_id",
    "aspect_food",
    "aspect_service",
    "aspect_price",
    "aspect_ambiance",
    "aspect_label_source",
    "source_dataset",
    "split",
)

# Core directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
UNIFIED_DATASET_PATH = PROCESSED_DATA_DIR / "reviews_unified.csv"
PREPROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "reviews_preprocessed.csv"
DATASET_SUMMARY_PATH = PROCESSED_DATA_DIR / "dataset_summary.json"
SEMEVAL_ABSA_DATASET_PATH = (
    PROCESSED_DATA_DIR / "semeval_aspect_sentiment.csv"
)
EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"
EDA_REPORT_PATH = DOCS_DIR / "EDA_REPORT.md"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
LOGREG_SENTIMENT_PATH = SAVED_MODELS_DIR / "tfidf_logreg_sentiment.joblib"
SVM_SENTIMENT_PATH = SAVED_MODELS_DIR / "tfidf_svm_sentiment.joblib"
ASPECT_CLASSIFIER_PATH = SAVED_MODELS_DIR / "tfidf_logreg_aspects.joblib"
TRANSFORMER_SENTIMENT_DIR = SAVED_MODELS_DIR / "distilmbert_sentiment"
XLMR_SENTIMENT_DIR = SAVED_MODELS_DIR / "xlmr_sentiment"
MODEL_METRICS_PATH = SAVED_MODELS_DIR / "evaluation_metrics.json"
MODEL_EVAL_REPORT_PATH = DOCS_DIR / "MODEL_EVALUATION.md"

DEFAULT_TRANSFORMER_CHECKPOINT = "distilbert-base-multilingual-cased"
XLMR_TRANSFORMER_CHECKPOINT = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
TESTS_DIR = BASE_DIR / "tests"
