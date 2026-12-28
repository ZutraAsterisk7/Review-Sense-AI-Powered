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
from src.data.tagging import (
    detect_aspects_lexicon,
    find_aspect_matches,
)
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


def extract_aspect_evidence(
    raw_text: str,
) -> dict[str, list[str]]:
    """
    Extract aspect-specific evidence while avoiding obvious contextual
    Food matches in price-only expressions.
    """
    aspect_matches = find_aspect_matches(raw_text)

    evidence_segments = re.split(
        r"(?<=[.!?;])"
        r"|,\s*"
        r"|\b(?:but|however|though|although|yet|while|whereas|"
        r"tapi|tetapi|tp|cuma|namun|walaupun|manakala)\b",
        raw_text,
        flags=re.IGNORECASE,
    )

    evidence_segments = [
        segment.strip(" ,-\t\n\r")
        for segment in evidence_segments
        if len(segment.strip(" ,-\t\n\r")) >= 3
    ]

    # Food words appearing in price-only expressions are contextual mentions.
    price_context_patterns = [
        re.compile(
            r"\b(?:harga|price|cost|bill|mahal|murah|expensive|"
            r"cheap|overpriced|affordable|berbaloi|berpatutan)\b",
            flags=re.IGNORECASE,
        )
    ]

    evidence: dict[str, list[str]] = {}

    for aspect, matches in aspect_matches.items():
        aspect_evidence = []

        for match in matches:
            keyword = match["text"]

            for segment in evidence_segments:
                if not re.search(
                    rf"\b{re.escape(keyword)}\b",
                    segment,
                    flags=re.IGNORECASE,
                ):
                    continue

                # Do not treat Food as independently evaluated when the
                # segment only expresses a price-related opinion.
                if aspect == "aspect_food":
                    has_price_context = any(
                        pattern.search(segment)
                        for pattern in price_context_patterns
                    )

                    has_food_opinion = re.search(
                        r"\b(?:sedap|lazat|enak|tasty|delicious|"
                        r"yummy|fresh|stale|bland|salty|sweet|"
                        r"rangup|lembut|liat|masin|manis|tawar|"
                        r"pedas|pahit|masam|basi|hangit)\b",
                        segment,
                        flags=re.IGNORECASE,
                    )

                    if has_price_context and not has_food_opinion:
                        continue

                if segment not in aspect_evidence:
                    aspect_evidence.append(segment)

        evidence[aspect] = aspect_evidence

    return evidence



def infer_aspect_sentiments(
    result: ReviewAnalysisResult,
    analyzer: ReviewSenseAnalyzer,
    aspect_threshold: float = 0.50,
) -> list[AspectSentimentDetail]:
    """Infer aspect sentiment using aspect-specific evidence and trained models."""

    # Extract text evidence associated with each aspect.
    aspect_evidence = extract_aspect_evidence(result.raw_text)

    # Collect unique evidence segments to avoid repeated model inference.
    unique_segments = list(
        dict.fromkeys(
            segment
            for segments in aspect_evidence.values()
            for segment in segments
        )
    )

    # Run the existing trained sentiment classifier on the evidence.
    segment_results = (
        analyzer.analyze_batch(unique_segments)
        if unique_segments
        else []
    )

    # Match each evidence segment to its corresponding prediction.
    segment_predictions = dict(zip(unique_segments, segment_results))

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

        # Retrieve evidence specifically associated with this aspect.
        matching_segments = aspect_evidence.get(f"aspect_{cat}", [])

        if matching_segments:
            # Average the trained model's probabilities across evidence segments.
            avg_probs = {
                "negative": 0.0,
                "neutral": 0.0,
                "positive": 0.0,
            }

            valid_count = 0

            for segment in matching_segments:
                prediction = segment_predictions.get(segment)

                if prediction is None:
                    continue

                for label in avg_probs:
                    avg_probs[label] += prediction.sentiment_probabilities.get(
                        label, 0.0
                    )
                valid_count += 1

            if valid_count > 0:
                avg_probs = {
                    label: probability / valid_count
                    for label, probability in avg_probs.items()
                }

                asp_sent = max(avg_probs, key=avg_probs.get)
                asp_conf = avg_probs[asp_sent]
                evidence = " · ".join(matching_segments)
            else:
                # Fallback if evidence prediction is unavailable.
                asp_sent = result.sentiment
                asp_conf = result.sentiment_confidence
                evidence = result.raw_text.strip()

        else:
            # The aspect may be mentioned as context without independent
            # opinion evidence. Do not invent an aspect sentiment.
            asp_sent = None
            asp_conf = None
            evidence = None

        details.append(
            AspectSentimentDetail(
                aspect=cat,
                display_name=display,
                mentioned=True,
                detection_confidence=round(det_prob, 4),
                sentiment=asp_sent,
                sentiment_confidence=(
                    None if asp_conf is None else round(float(asp_conf), 4)
                ),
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
