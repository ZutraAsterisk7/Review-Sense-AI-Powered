"""Classical Machine Learning models for bilingual sentiment and aspect classification.

Combines word n-gram TF-IDF (1-2) with character-within-word-boundary TF-IDF (3-5)
to handle both English/Malay bigrams ('tidak sedap', 'not good') and Malay morphological
variations or informal spelling variants.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from config.settings import (
    ASPECT_CLASSIFIER_PATH,
    ASPECT_COLUMNS,
    LOGREG_SENTIMENT_PATH,
    SVM_SENTIMENT_PATH,
)


def build_bilingual_tfidf_features(
    max_word_features: int = 35000,
    max_char_features: int = 35000,
) -> FeatureUnion:
    """Create a hybrid word (1-2 ngram) + character (3-5 char_wb) TF-IDF extractor."""
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=max_word_features,
        sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        max_features=max_char_features,
        sublinear_tf=True,
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ]
    )


def build_logreg_sentiment_pipeline(random_state: int = 42) -> Pipeline:
    """Build TF-IDF + class-balanced Logistic Regression 3-class sentiment pipeline."""
    return Pipeline(
        steps=[
            ("features", build_bilingual_tfidf_features()),
            (
                "clf",
                LogisticRegression(
                    C=1.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_svm_sentiment_pipeline(random_state: int = 42) -> Pipeline:
    """Build TF-IDF + probability-calibrated LinearSVC 3-class sentiment pipeline."""
    base_svm = LinearSVC(
        C=0.75,
        class_weight="balanced",
        max_iter=3000,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("features", build_bilingual_tfidf_features()),
            ("clf", CalibratedClassifierCV(estimator=base_svm, cv=3)),
        ]
    )


def build_aspect_classifier_pipeline(random_state: int = 42) -> Pipeline:
    """Build TF-IDF + MultiOutput Logistic Regression for 4 restaurant aspects."""
    base_lr = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("features", build_bilingual_tfidf_features()),
            ("clf", MultiOutputClassifier(estimator=base_lr)),
        ]
    )


def train_and_save_classical_models(
    train_df: pd.DataFrame,
    logreg_path: Path = LOGREG_SENTIMENT_PATH,
    svm_path: Path = SVM_SENTIMENT_PATH,
    aspect_path: Path = ASPECT_CLASSIFIER_PATH,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Fit Logistic Regression, LinearSVC, and Multi-Label Aspect models on train split."""
    x_train = train_df["clean_text_tfidf"].astype(str).tolist()
    y_sent = train_df["sentiment_id"].astype(int).to_numpy()
    y_aspects = train_df[list(ASPECT_COLUMNS)].astype(int).to_numpy()

    logreg_pipe = build_logreg_sentiment_pipeline(random_state=random_state)
    logreg_pipe.fit(x_train, y_sent)
    logreg_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg_pipe, logreg_path)

    svm_pipe = build_svm_sentiment_pipeline(random_state=random_state)
    svm_pipe.fit(x_train, y_sent)
    svm_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm_pipe, svm_path)

    aspect_pipe = build_aspect_classifier_pipeline(random_state=random_state)
    aspect_pipe.fit(x_train, y_aspects)
    aspect_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(aspect_pipe, aspect_path)

    return {
        "tfidf_logreg": logreg_pipe,
        "tfidf_svm": svm_pipe,
        "tfidf_aspects": aspect_pipe,
    }


def predict_aspect_probabilities(
    aspect_pipeline: Pipeline,
    tfidf_texts: list[str],
) -> np.ndarray:
    """Return an (N, 4) array of positive-class aspect probabilities."""
    proba_list = aspect_pipeline.predict_proba(tfidf_texts)
    # MultiOutputClassifier returns a list of 4 arrays, each shaped (N, 2)
    pos_cols = [p[:, 1] for p in proba_list]
    return np.column_stack(pos_cols)
