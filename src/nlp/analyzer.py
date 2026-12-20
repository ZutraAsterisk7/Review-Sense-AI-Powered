"""Unified NLP inference service for ReviewSense AI.

Integrates Stage 2 preprocessing, EN/BM/Mixed language identification, and
Stage 3 trained sentiment + multi-label aspect classifiers (supporting both
Classical ML baselines and the fine-tuned DistilmBERT Multilingual Transformer).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config.settings import (
    ASPECT_CATEGORIES,
    ASPECT_CLASSIFIER_PATH,
    ID_TO_SENTIMENT,
    LOGREG_SENTIMENT_PATH,
    MODEL_METRICS_PATH,
    SVM_SENTIMENT_PATH,
    TRANSFORMER_SENTIMENT_DIR,
    XLMR_SENTIMENT_DIR,
)
from src.data.tagging import detect_aspects_lexicon
from src.models.classical import predict_aspect_probabilities
from src.preprocessing import identify_language, preprocess_review

VALID_BACKENDS: tuple[str, ...] = (
    "xlm_roberta",
    "distilmbert",
    "tfidf_logreg",
    "tfidf_svm",
)


@dataclass(frozen=True)
class ReviewAnalysisResult:
    """Structured analysis output for a single bilingual restaurant review."""

    raw_text: str
    clean_text_transformer: str
    clean_text_tfidf: str
    language: str
    language_confidence: float
    sentiment: str
    sentiment_confidence: float
    sentiment_probabilities: dict[str, float]
    detected_aspects: list[str]
    aspect_probabilities: dict[str, float]
    model_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_available_backends(
    logreg_path: Path = LOGREG_SENTIMENT_PATH,
    svm_path: Path = SVM_SENTIMENT_PATH,
    transformer_dir: Path = TRANSFORMER_SENTIMENT_DIR,
    xlmr_dir: Path = XLMR_SENTIMENT_DIR,
) -> tuple[str, ...]:
    """Return tuple of model backends whose trained weight files are present on disk."""
    avail: list[str] = []
    if (xlmr_dir / "config.json").exists():
        avail.append("xlm_roberta")
    if (transformer_dir / "config.json").exists():
        avail.append("distilmbert")
    if logreg_path.exists():
        avail.append("tfidf_logreg")
    if svm_path.exists():
        avail.append("tfidf_svm")
    return tuple(avail) if avail else ("tfidf_logreg",)


def get_default_best_backend(metrics_path: Path = MODEL_METRICS_PATH) -> str:
    """Read the highest-Macro-F1 sentiment model backend from evaluation_metrics.json."""
    available = set(get_available_backends())
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = data.get("best_sentiment_model")
        if best in VALID_BACKENDS and best in available:
            return str(best)
    if "xlm_roberta" in available:
        return "xlm_roberta"
    if "distilmbert" in available:
        return "distilmbert"
    return "tfidf_logreg"


class ReviewSenseAnalyzer:
    """Production NLP analyzer loading trained Classical ML and Transformer artifacts."""

    def __init__(
        self,
        backend: str | None = None,
        aspect_threshold: float = 0.5,
        logreg_path: Path = LOGREG_SENTIMENT_PATH,
        svm_path: Path = SVM_SENTIMENT_PATH,
        aspect_path: Path = ASPECT_CLASSIFIER_PATH,
        transformer_dir: Path = TRANSFORMER_SENTIMENT_DIR,
        xlmr_dir: Path = XLMR_SENTIMENT_DIR,
    ) -> None:
        resolved_backend = backend or get_default_best_backend()
        if resolved_backend not in VALID_BACKENDS:
            raise ValueError(
                f"Unknown backend '{resolved_backend}'. Choose from {VALID_BACKENDS}."
            )

        if not aspect_path.exists():
            raise FileNotFoundError(
                f"Trained aspect model not found at {aspect_path}. "
                "Run `python scripts/train_and_evaluate.py` first."
            )

        self.backend = resolved_backend
        self.aspect_threshold = aspect_threshold
        self._aspect_model = joblib.load(aspect_path)
        self._classical_model: Any = None
        self._transformer_model: Any = None

        if self.backend == "tfidf_logreg":
            if not logreg_path.exists():
                raise FileNotFoundError(f"Missing model artifact: {logreg_path}")
            self._classical_model = joblib.load(logreg_path)
        elif self.backend == "tfidf_svm":
            if not svm_path.exists():
                raise FileNotFoundError(f"Missing model artifact: {svm_path}")
            self._classical_model = joblib.load(svm_path)
        elif self.backend == "distilmbert":
            if not (transformer_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"Missing fine-tuned Transformer in {transformer_dir}"
                )
            from src.models.transformer import TransformerSentimentPredictor

            self._transformer_model = TransformerSentimentPredictor(
                model_dir=transformer_dir
            )
        elif self.backend == "xlm_roberta":
            if not (xlmr_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"Missing fine-tuned XLM-RoBERTa in {xlmr_dir}"
                )
            from src.models.transformer import TransformerSentimentPredictor

            self._transformer_model = TransformerSentimentPredictor(
                model_dir=xlmr_dir
            )

    def analyze_batch(self, raw_texts: list[str]) -> list[ReviewAnalysisResult]:
        """Run end-to-end preprocessing, language ID, sentiment, and aspect inference."""
        if not raw_texts:
            return []

        preprocessed = [preprocess_review(t) for t in raw_texts]
        lang_results = [identify_language(p.clean_text_transformer) for p in preprocessed]

        tfidf_texts = [p.clean_text_tfidf for p in preprocessed]
        tx_texts = [p.clean_text_transformer for p in preprocessed]

        if self.backend in ("distilmbert", "xlm_roberta"):
            sent_probas = self._transformer_model.predict_proba(tx_texts)
        else:
            sent_probas = np.asarray(self._classical_model.predict_proba(tfidf_texts))

        aspect_probas = predict_aspect_probabilities(self._aspect_model, tfidf_texts)

        results: list[ReviewAnalysisResult] = []
        for idx, raw in enumerate(raw_texts):
            s_prob = sent_probas[idx]
            pred_id = int(np.argmax(s_prob))
            pred_sent = ID_TO_SENTIMENT[pred_id]
            sent_conf = round(float(s_prob[pred_id]), 4)
            sent_prob_map = {
                ID_TO_SENTIMENT[i]: round(float(s_prob[i]), 4) for i in range(3)
            }

            a_prob = aspect_probas[idx]
            # Hybrid ML + normalized bilingual domain lexicon: preserves ML generalization
            # to unseen dishes while ensuring low-frequency Bahasa Melayu restaurant terms
            # (e.g., 'meja kotor', 'suasana selesa') are never missed.
            lex_hits = detect_aspects_lexicon(preprocessed[idx].clean_text_tfidf)
            aspect_prob_map: dict[str, float] = {}
            for j, cat in enumerate(ASPECT_CATEGORIES):
                ml_p = float(a_prob[j])
                if lex_hits.get(f"aspect_{cat}", 0) == 1:
                    blended_p = max(ml_p, 0.65 + 0.35 * ml_p)
                else:
                    blended_p = ml_p
                aspect_prob_map[cat] = round(blended_p, 4)
            detected = [
                cat
                for cat, prob in aspect_prob_map.items()
                if prob >= self.aspect_threshold
            ]

            results.append(
                ReviewAnalysisResult(
                    raw_text=str(raw),
                    clean_text_transformer=preprocessed[idx].clean_text_transformer,
                    clean_text_tfidf=preprocessed[idx].clean_text_tfidf,
                    language=lang_results[idx].language,
                    language_confidence=lang_results[idx].confidence,
                    sentiment=pred_sent,
                    sentiment_confidence=sent_conf,
                    sentiment_probabilities=sent_prob_map,
                    detected_aspects=detected,
                    aspect_probabilities=aspect_prob_map,
                    model_backend=self.backend,
                )
            )

        return results

    def analyze(self, raw_text: str) -> ReviewAnalysisResult:
        """Analyze a single restaurant review string."""
        if not str(raw_text).strip():
            raise ValueError("Review text cannot be empty.")
        return self.analyze_batch([raw_text])[0]
