"""Batch CSV analysis, restaurant business insights, and demo review presets."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import ASPECT_CATEGORIES
from src.nlp import ReviewSenseAnalyzer

# Curated bilingual sample reviews for instant single-review and batch CSV demos
SAMPLE_DEMO_REVIEWS: tuple[dict[str, str], ...] = (
    {
        "preset_label": "English — Praising Food, Price & Friendly Service",
        "outlet": "KL Bukit Bintang",
        "review_text": (
            "The chicken satay and nasi goreng were delicious, prices were super "
            "reasonable, and our waiter was very attentive!"
        ),
    },
    {
        "preset_label": "Bahasa Melayu (Informal Slang) — Food, Hygiene & Slow Service Complaint",
        "outlet": "Shah Alam Seksyen 7",
        "review_text": (
            "Mknn kt kdai ni x sdp langsung!! Meja kotor, hrga mhl gila & svs sgt lmbt..."
        ),
    },
    {
        "preset_label": "Mixed / Manglish — Great Food & Cozy Place, Slow Lunch Service",
        "outlet": "Petaling Jaya SS15",
        "review_text": (
            "Nasi lemak and teh tarik memang sedap2 belaka, cozy place, tapi the "
            "service was super slow during lunch."
        ),
    },
    {
        "preset_label": "Bahasa Melayu (Formal) — Clean Restaurant & Fresh Dishes",
        "outlet": "Penang Georgetown",
        "review_text": (
            "Restoran sangat bersih dan selesa, layanan pekerja mesra, lauk semua "
            "segar dan harga amat berpatutan!"
        ),
    },
    {
        "preset_label": "English — Overpriced & Rude Staff",
        "outlet": "KL Bukit Bintang",
        "review_text": (
            "Overpriced tiny portions, bland soup, and the cashier was rude when we asked for water."
        ),
    },
    {
        "preset_label": "Bahasa Melayu — Tasty Food, Hard Parking",
        "outlet": "Johor Bahru",
        "review_text": (
            "Ayam penyet dan sambal memang padu sedap, cuma parking kereta agak susah waktu malam."
        ),
    },
    {
        "preset_label": "English — Average / Neutral Dining Experience",
        "outlet": "Petaling Jaya SS15",
        "review_text": (
            "Decent lunch spot. The noodles were okay, nothing special, average price for the area."
        ),
    },
    {
        "preset_label": "Mixed / Manglish — Fast Delivery & Worth the Price",
        "outlet": "Shah Alam Seksyen 7",
        "review_text": (
            "Order sampai sangat cepat, packaging kemas and the burger tasted really good, memang berbaloi!"
        ),
    },
    {
        "preset_label": "Bahasa Melayu — Cold Food & Long Wait",
        "outlet": "Penang Georgetown",
        "review_text": (
            "Tunggu hampir sejam baru pesanan sampai, nasi dah sejuk dan kuah tawar."
        ),
    },
    {
        "preset_label": "English — Great Ambiance & Coffee",
        "outlet": "Johor Bahru",
        "review_text": (
            "Lovely quiet cafe atmosphere with comfortable seating, clean tables, and rich espresso."
        ),
    },
)


def build_sample_demo_dataframe() -> pd.DataFrame:
    """Return a clean sample DataFrame for one-click batch CSV demonstration."""
    return pd.DataFrame(
        [
            {
                "review_id": f"DEMO_{idx:03d}",
                "outlet": item["outlet"],
                "review_text": item["review_text"],
            }
            for idx, item in enumerate(SAMPLE_DEMO_REVIEWS, start=1)
        ]
    )


def analyze_dataframe_reviews(
    df: pd.DataFrame,
    text_column: str,
    analyzer: ReviewSenseAnalyzer,
    chunk_size: int = 128,
) -> pd.DataFrame:
    """Run batch NLP inference on `df[text_column]` and append structured prediction columns."""
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in DataFrame.")

    working = df.copy()
    valid_mask = working[text_column].notna() & (
        working[text_column].astype(str).str.strip() != ""
    )
    working = working[valid_mask].reset_index(drop=True)
    if working.empty:
        raise ValueError("No non-empty reviews found in the selected column.")

    texts = working[text_column].astype(str).tolist()
    all_results = []
    for start in range(0, len(texts), chunk_size):
        all_results.extend(analyzer.analyze_batch(texts[start : start + chunk_size]))

    working["detected_language"] = [r.language for r in all_results]
    working["language_confidence"] = [r.language_confidence for r in all_results]
    working["predicted_sentiment"] = [r.sentiment for r in all_results]
    working["sentiment_confidence"] = [r.sentiment_confidence for r in all_results]
    working["prob_positive"] = [
        r.sentiment_probabilities["positive"] for r in all_results
    ]
    working["prob_neutral"] = [
        r.sentiment_probabilities["neutral"] for r in all_results
    ]
    working["prob_negative"] = [
        r.sentiment_probabilities["negative"] for r in all_results
    ]
    working["detected_aspects"] = [
        ", ".join(r.detected_aspects) if r.detected_aspects else "none"
        for r in all_results
    ]
    for cat in ASPECT_CATEGORIES:
        working[f"aspect_{cat}"] = [
            int(cat in r.detected_aspects) for r in all_results
        ]
        working[f"prob_aspect_{cat}"] = [
            r.aspect_probabilities[cat] for r in all_results
        ]
    working["clean_text_tfidf"] = [r.clean_text_tfidf for r in all_results]
    working["model_backend"] = [r.model_backend for r in all_results]
    return working


def summarize_batch_results(analyzed_df: pd.DataFrame) -> dict[str, Any]:
    """Compute actionable restaurant KPIs and aspect-by-sentiment tables from analyzed rows."""
    total = len(analyzed_df)
    sent_counts = analyzed_df["predicted_sentiment"].value_counts().to_dict()
    lang_counts = analyzed_df["detected_language"].value_counts().to_dict()

    pos_n = int(sent_counts.get("positive", 0))
    neu_n = int(sent_counts.get("neutral", 0))
    neg_n = int(sent_counts.get("negative", 0))

    aspect_rows: list[dict[str, Any]] = []
    for cat in ASPECT_CATEGORIES:
        col = f"aspect_{cat}"
        sub = analyzed_df[analyzed_df[col] == 1]
        sub_vc = sub["predicted_sentiment"].value_counts().to_dict()
        mentions = int(len(sub))
        a_pos = int(sub_vc.get("positive", 0))
        a_neu = int(sub_vc.get("neutral", 0))
        a_neg = int(sub_vc.get("negative", 0))
        neg_rate = round((100.0 * a_neg / mentions), 1) if mentions > 0 else 0.0
        pos_rate = round((100.0 * a_pos / mentions), 1) if mentions > 0 else 0.0
        aspect_rows.append(
            {
                "aspect": cat.capitalize(),
                "mentions": mentions,
                "positive": a_pos,
                "neutral": a_neu,
                "negative": a_neg,
                "positive_rate_pct": pos_rate,
                "negative_rate_pct": neg_rate,
            }
        )

    mentioned_aspects = [r for r in aspect_rows if r["mentions"] > 0]
    top_praised = (
        max(mentioned_aspects, key=lambda r: (r["positive"], r["positive_rate_pct"]))[
            "aspect"
        ]
        if mentioned_aspects
        else "N/A"
    )
    top_complained = (
        max(mentioned_aspects, key=lambda r: (r["negative"], r["negative_rate_pct"]))[
            "aspect"
        ]
        if mentioned_aspects and any(r["negative"] > 0 for r in mentioned_aspects)
        else "None"
    )

    return {
        "total_reviews": total,
        "positive_count": pos_n,
        "neutral_count": neu_n,
        "negative_count": neg_n,
        "positive_pct": round(100.0 * pos_n / max(1, total), 1),
        "negative_pct": round(100.0 * neg_n / max(1, total), 1),
        "by_sentiment": {
            "positive": pos_n,
            "neutral": neu_n,
            "negative": neg_n,
        },
        "by_language": {k: int(v) for k, v in lang_counts.items()},
        "top_praised_aspect": top_praised,
        "top_complained_aspect": top_complained,
        "aspect_breakdown": aspect_rows,
    }
