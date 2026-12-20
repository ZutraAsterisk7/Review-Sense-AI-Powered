"""Clause-aware aspect-level sentiment inference and result explanation builder.

Uses ONLY the existing trained `ReviewSenseAnalyzer` models (no mock or hardcoded
sentiments). Splits multi-aspect reviews into discourse clauses so contrastive
reviews like "The food was delicious, but the service was terrible" evaluate each
detected aspect against its relevant clause via the trained sentiment classifier.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from config.settings import ASPECT_CATEGORIES
from src.data.tagging import detect_aspects_lexicon
from src.nlp.analyzer import ReviewAnalysisResult, ReviewSenseAnalyzer
from src.preprocessing import preprocess_review

ASPECT_DISPLAY_NAMES: dict[str, str] = {
    "food": "Food",
    "service": "Service",
    "price": "Price",
    "ambiance": "Ambience",
}

BACKEND_SHORT_NAMES: dict[str, str] = {
    "xlm_roberta": "XLM-RoBERTa Transformer",
    "distilmbert": "DistilmBERT Transformer",
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Calibrated LinearSVC",
}

LANGUAGE_FULL_NAMES: dict[str, str] = {
    "en": "English",
    "ms": "Bahasa Melayu",
    "mixed": "Malaysian Manglish / Mixed (EN + BM)",
}

# Discourse boundary splitter for contrastive & multi-clause restaurant reviews
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;]+)"
    r"|(?:\s*,\s*(?=(?:but|however|though|although|yet|while|whereas|and|tapi|tetapi|tp|cuma|namun|walaupun|manakala|dan|&)\b))"
    r"|(?:\b(?:but|however|though|although|yet|while|whereas|tapi|tetapi|tp|cuma|namun|walaupun|manakala)\b)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class AspectSentimentDetail:
    """Model-backed detection and polarity result for one restaurant aspect."""

    aspect: str
    display_name: str
    mentioned: bool
    detection_confidence: float
    sentiment: str | None
    sentiment_confidence: float | None
    evidence_clause: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_into_discourse_clauses(raw_text: str) -> list[str]:
    """Segment a review into meaningful clauses around punctuation and contrast markers."""
    parts = [p.strip(" ,-\t\n\r") for p in _CLAUSE_SPLIT_RE.split(str(raw_text))]
    clauses = [p for p in parts if len(p) >= 3]
    if len(clauses) <= 1 and "," in str(raw_text):
        # Secondary comma split when multiple aspects sit in comma-separated phrases
        comma_parts = [p.strip() for p in str(raw_text).split(",") if len(p.strip()) >= 4]
        if len(comma_parts) > 1:
            return comma_parts
    return clauses if clauses else [str(raw_text).strip()]


def infer_aspect_sentiments(
    result: ReviewAnalysisResult,
    analyzer: ReviewSenseAnalyzer,
    aspect_threshold: float = 0.50,
) -> list[AspectSentimentDetail]:
    """Infer aspect-level sentiment for Food, Service, Price, and Ambience using `analyzer`."""
    clauses = split_into_discourse_clauses(result.raw_text)

    # Run a single batched model forward pass over clauses if the review has multiple clauses
    clause_results: list[ReviewAnalysisResult] = (
        analyzer.analyze_batch(clauses) if len(clauses) > 1 else [result]
    )

    clause_lex_hits: list[dict[str, int]] = [
        detect_aspects_lexicon(preprocess_review(c).clean_text_tfidf) for c in clauses
    ]

    details: list[AspectSentimentDetail] = []
    for cat in ASPECT_CATEGORIES:
        det_prob = float(result.aspect_probabilities.get(cat, 0.0))
        mentioned = det_prob >= aspect_threshold
        display = ASPECT_DISPLAY_NAMES.get(cat, cat.capitalize())

        if not mentioned:
            details.append(
                AspectSentimentDetail(
                    aspect=cat,
                    display_name=display,
                    mentioned=False,
                    detection_confidence=round(det_prob, 4),
                    sentiment=None,
                    sentiment_confidence=None,
                    evidence_clause=None,
                )
            )
            continue

        # Locate clauses that specifically discuss this aspect
        matching_indices = [
            idx
            for idx, lex in enumerate(clause_lex_hits)
            if lex.get(f"aspect_{cat}", 0) == 1
        ]
        if not matching_indices and len(clause_results) > 1:
            # Fall back to the clause where the trained aspect model gives highest probability
            best_idx = max(
                range(len(clause_results)),
                key=lambda i: clause_results[i].aspect_probabilities.get(cat, 0.0),
            )
            if clause_results[best_idx].aspect_probabilities.get(cat, 0.0) >= 0.35:
                matching_indices = [best_idx]

        if not matching_indices or len(clause_results) == 1:
            asp_sent = result.sentiment
            asp_conf = result.sentiment_confidence
            evidence = result.raw_text.strip()
        elif len(matching_indices) == 1:
            c_res = clause_results[matching_indices[0]]
            asp_sent = c_res.sentiment
            asp_conf = c_res.sentiment_confidence
            evidence = clauses[matching_indices[0]]
        else:
            # Average the trained model's probability vectors across matching clauses
            avg_probs = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
            for idx in matching_indices:
                for s_label, prob_val in clause_results[idx].sentiment_probabilities.items():
                    avg_probs[s_label] += prob_val / len(matching_indices)
            asp_sent = max(avg_probs, key=lambda k: avg_probs[k])
            asp_conf = round(float(avg_probs[asp_sent]), 4)
            evidence = " · ".join(clauses[idx] for idx in matching_indices)

        details.append(
            AspectSentimentDetail(
                aspect=cat,
                display_name=display,
                mentioned=True,
                detection_confidence=round(det_prob, 4),
                sentiment=asp_sent,
                sentiment_confidence=round(float(asp_conf), 4),
                evidence_clause=evidence,
            )
        )

    return details


def build_result_explanation(
    result: ReviewAnalysisResult,
    aspect_details: list[AspectSentimentDetail],
) -> str:
    """Create a concise, factual explanation grounded strictly in model outputs."""
    model_name = BACKEND_SHORT_NAMES.get(result.model_backend, result.model_backend)
    lang_name = LANGUAGE_FULL_NAMES.get(result.language, result.language)
    conf_pct = result.sentiment_confidence * 100.0

    mentioned = [d for d in aspect_details if d.mentioned]
    parts: list[str] = [
        f"**{model_name}** classified this **{lang_name}** review as "
        f"**{result.sentiment.capitalize()}** ({conf_pct:.1f}% confidence)."
    ]

    if mentioned:
        aspect_summaries = [
            f"**{d.display_name}** ({(d.sentiment or 'neutral').capitalize()}, "
            f"{(d.sentiment_confidence or 0.0) * 100:.0f}%)"
            for d in mentioned
        ]
        distinct_polarities = {d.sentiment for d in mentioned if d.sentiment}
        if "positive" in distinct_polarities and "negative" in distinct_polarities:
            parts.append(
                "Clause-level analysis detected **mixed/contrastive feedback** across "
                f"topics: {', '.join(aspect_summaries)}."
            )
        else:
            parts.append(
                f"Detected dining topics and aspect sentiments: {', '.join(aspect_summaries)}."
            )
    else:
        parts.append(
            "No specific Food, Service, Price, or Ambience aspect exceeded the active "
            "detection threshold, so the prediction reflects general overall sentiment."
        )

    if result.raw_text.strip().lower() != result.clean_text_tfidf.strip().lower():
        parts.append(
            "Preprocessing standardized informal contractions/slang into normalized tokens "
            f"(`{result.clean_text_tfidf}`) prior to feature evaluation."
        )

    return " ".join(parts)
