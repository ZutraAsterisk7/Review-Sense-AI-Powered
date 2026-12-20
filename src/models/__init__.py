"""Model training, loading, and academic evaluation package for ReviewSense AI."""

from src.models.classical import (
    build_aspect_classifier_pipeline,
    build_bilingual_tfidf_features,
    build_logreg_sentiment_pipeline,
    build_svm_sentiment_pipeline,
    predict_aspect_probabilities,
    train_and_save_classical_models,
)

__all__ = [
    "build_aspect_classifier_pipeline",
    "build_bilingual_tfidf_features",
    "build_logreg_sentiment_pipeline",
    "build_svm_sentiment_pipeline",
    "predict_aspect_probabilities",
    "train_and_save_classical_models",
]
