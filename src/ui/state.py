"""Centralized Streamlit session state, cached model loaders, and verified corpus queries."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import (
    ASPECT_CATEGORIES,
    EDA_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    PREPROCESSED_DATASET_PATH,
)
from src.nlp import ReviewSenseAnalyzer, get_default_best_backend
from src.nlp.aspect_sentiment import ASPECT_DISPLAY_NAMES

BACKEND_LABELS: dict[str, str] = {
    "xlm_roberta": "XLM-RoBERTa Multilingual Transformer (12-Layer Flagship)",
    "distilmbert": "DistilmBERT Multilingual Transformer (6-Layer Baseline)",
    "tfidf_logreg": "TF-IDF + Logistic Regression (Fast Classical Baseline 1)",
    "tfidf_svm": "TF-IDF + Calibrated LinearSVC (Margin Classical Baseline 2)",
}


def init_app_state() -> None:
    """Initialize cross-page session state keys once per user session."""
    if "selected_backend" not in st.session_state:
        st.session_state.selected_backend = get_default_best_backend()
    if "aspect_threshold" not in st.session_state:
        st.session_state.aspect_threshold = 0.50
    if "live_review_text" not in st.session_state:
        st.session_state.live_review_text = (
            "The food was delicious, but the service was terrible."
        )
    if "live_language_hint" not in st.session_state:
        st.session_state.live_language_hint = "Auto-detect"
    if "last_live_payload" not in st.session_state:
        st.session_state.last_live_payload = None
    if "last_batch_payload" not in st.session_state:
        st.session_state.last_batch_payload = None
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = []


@st.cache_resource(show_spinner="Loading trained NLP model...")
def get_cached_analyzer(backend: str) -> ReviewSenseAnalyzer:
    """Cache one ReviewSenseAnalyzer instance per model architecture."""
    return ReviewSenseAnalyzer(backend=backend)


@st.cache_data(show_spinner=False)
def get_hardware_badge_text() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU · {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return "CPU Runtime"


@st.cache_data(show_spinner=False)
def load_eda_summary() -> dict[str, Any]:
    if not EDA_SUMMARY_PATH.exists():
        return {}
    return json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_eval_metrics() -> dict[str, Any]:
    if not MODEL_METRICS_PATH.exists():
        return {}
    return json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_corpus_dataframe() -> pd.DataFrame:
    """Load the full 13,182-row preprocessed bilingual dataset once into memory."""
    if not PREPROCESSED_DATASET_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(PREPROCESSED_DATASET_PATH)


def compute_filtered_insights(
    df: pd.DataFrame,
    languages: list[str],
    sentiments: list[str],
) -> dict[str, Any]:
    """Compute real filtered sentiment, aspect, praise, and complaint statistics."""
    if df.empty:
        return {"total": 0}

    sub = df
    if languages:
        sub = sub[sub["language"].isin(languages)]
    if sentiments:
        sub = sub[sub["sentiment"].isin(sentiments)]

    total = int(len(sub))
    if total == 0:
        return {"total": 0}

    sent_vc = sub["sentiment"].value_counts().to_dict()
    pos_n = int(sent_vc.get("positive", 0))
    neu_n = int(sent_vc.get("neutral", 0))
    neg_n = int(sent_vc.get("negative", 0))

    lang_vc = {k: int(v) for k, v in sub["language"].value_counts().to_dict().items()}

    aspect_rows: list[dict[str, Any]] = []
    for cat in ASPECT_CATEGORIES:
        col = f"aspect_{cat}"
        a_sub = sub[sub[col] == 1]
        a_vc = a_sub["sentiment"].value_counts().to_dict()
        mentions = int(len(a_sub))
        aspect_rows.append(
            {
                "Aspect": ASPECT_DISPLAY_NAMES.get(cat, cat.capitalize()),
                "aspect_key": cat,
                "Mentions": mentions,
                "Positive": int(a_vc.get("positive", 0)),
                "Neutral": int(a_vc.get("neutral", 0)),
                "Negative": int(a_vc.get("negative", 0)),
            }
        )

    aspect_rows_sorted = sorted(aspect_rows, key=lambda r: r["Mentions"], reverse=True)
    most_discussed = (
        aspect_rows_sorted[0]["Aspect"]
        if aspect_rows_sorted and aspect_rows_sorted[0]["Mentions"] > 0
        else "None"
    )

    # Authentic sample positive feedback & complaints directly from dining-tagged rows
    has_any_aspect = (
        sub[[f"aspect_{c}" for c in ASPECT_CATEGORIES]].sum(axis=1) > 0
    )
    dining_sub = sub[has_any_aspect] if has_any_aspect.any() else sub

    pos_examples = (
        dining_sub[
            (dining_sub["sentiment"] == "positive")
            & (dining_sub["text"].astype(str).str.len().between(35, 220))
        ]
        .head(4)[["language", "text", "source_dataset"]]
        .to_dict(orient="records")
    )
    neg_examples = (
        dining_sub[
            (dining_sub["sentiment"] == "negative")
            & (dining_sub["text"].astype(str).str.len().between(35, 220))
        ]
        .head(4)[["language", "text", "source_dataset"]]
        .to_dict(orient="records")
    )

    return {
        "total": total,
        "positive_count": pos_n,
        "neutral_count": neu_n,
        "negative_count": neg_n,
        "positive_pct": round(100.0 * pos_n / total, 1),
        "neutral_pct": round(100.0 * neu_n / total, 1),
        "negative_pct": round(100.0 * neg_n / total, 1),
        "by_language": lang_vc,
        "most_discussed_aspect": most_discussed,
        "aspect_rows": aspect_rows,
        "positive_examples": pos_examples,
        "negative_examples": neg_examples,
        "filtered_df": sub,
    }
