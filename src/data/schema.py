"""Unified bilingual dataset schema validator and summary statistics generator."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from config.settings import (
    ASPECT_COLUMNS,
    SENTIMENT_TO_ID,
    SUPPORTED_LANGUAGES,
    UNIFIED_DATASET_COLUMNS,
    VALID_ASPECT_SOURCES,
    VALID_SPLITS,
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Return a lowercase, single-spaced representation for leakage-free deduplication."""
    return _WHITESPACE_RE.sub(" ", str(text).strip().lower())


def validate_unified_dataframe(df: pd.DataFrame) -> list[str]:
    """Validate a DataFrame against the ReviewSense AI unified schema.

    Returns a list of human-readable error strings (empty list means valid).
    """
    errors: list[str] = []

    expected_cols = list(UNIFIED_DATASET_COLUMNS)
    actual_cols = list(df.columns)
    if actual_cols != expected_cols:
        missing = [c for c in expected_cols if c not in actual_cols]
        extra = [c for c in actual_cols if c not in expected_cols]
        if missing:
            errors.append(f"Missing required columns: {missing}")
        if extra:
            errors.append(f"Unexpected extra columns: {extra}")
        if not missing and not extra:
            errors.append(
                f"Column order mismatch. Expected {expected_cols}, got {actual_cols}"
            )
        if missing:
            return errors

    if df.empty:
        errors.append("Dataset is empty (0 rows).")
        return errors

    # Null checks
    null_counts = df[expected_cols].isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        errors.append(f"Null values detected: {cols_with_nulls}")

    # Unique review_id check
    duplicate_ids = int(df["review_id"].duplicated().sum())
    if duplicate_ids > 0:
        errors.append(f"Found {duplicate_ids} duplicate review_id values.")

    # Non-empty text check
    empty_texts = int(df["text"].astype(str).str.strip().eq("").sum())
    if empty_texts > 0:
        errors.append(f"Found {empty_texts} empty/whitespace-only text rows.")

    # Language check
    invalid_langs = set(df["language"].unique()) - set(SUPPORTED_LANGUAGES)
    if invalid_langs:
        errors.append(f"Invalid language values: {sorted(invalid_langs)}")

    # Sentiment & sentiment_id consistency check
    invalid_sentiments = set(df["sentiment"].unique()) - set(SENTIMENT_TO_ID.keys())
    if invalid_sentiments:
        errors.append(f"Invalid sentiment values: {sorted(invalid_sentiments)}")
    else:
        expected_ids = df["sentiment"].map(SENTIMENT_TO_ID)
        mismatches = int((df["sentiment_id"] != expected_ids).sum())
        if mismatches > 0:
            errors.append(
                f"Found {mismatches} rows where sentiment and sentiment_id disagree."
            )

    # Aspect binary check
    for col in ASPECT_COLUMNS:
        invalid_vals = set(df[col].unique()) - {0, 1}
        if invalid_vals:
            errors.append(f"Column '{col}' has non-binary values: {sorted(invalid_vals)}")

    # Aspect label source check
    invalid_sources = set(df["aspect_label_source"].unique()) - set(VALID_ASPECT_SOURCES)
    if invalid_sources:
        errors.append(f"Invalid aspect_label_source values: {sorted(invalid_sources)}")

    # Split check
    invalid_splits = set(df["split"].unique()) - set(VALID_SPLITS)
    if invalid_splits:
        errors.append(f"Invalid split values: {sorted(invalid_splits)}")

    # Cross-split leakage check
    norm_texts = df["text"].map(normalize_for_dedup)
    split_counts_per_text = df.assign(_norm_text=norm_texts).groupby("_norm_text")["split"].nunique()
    leaked_texts = int((split_counts_per_text > 1).sum())
    if leaked_texts > 0:
        errors.append(
            f"Data leakage detected: {leaked_texts} normalized texts appear in multiple splits."
        )

    return errors


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Generate structured summary statistics for documentation and verification."""
    aspect_counts = {col: int(df[col].sum()) for col in ASPECT_COLUMNS}
    any_aspect_count = int((df[list(ASPECT_COLUMNS)].sum(axis=1) > 0).sum())

    return {
        "total_rows": int(len(df)),
        "by_split": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "by_language": {
            k: int(v) for k, v in df["language"].value_counts().to_dict().items()
        },
        "by_sentiment": {
            k: int(v) for k, v in df["sentiment"].value_counts().to_dict().items()
        },
        "by_source_dataset": {
            k: int(v) for k, v in df["source_dataset"].value_counts().to_dict().items()
        },
        "by_aspect_label_source": {
            k: int(v)
            for k, v in df["aspect_label_source"].value_counts().to_dict().items()
        },
        "aspect_mentions": aspect_counts,
        "rows_with_at_least_one_aspect": any_aspect_count,
        "avg_char_length": round(float(df["text"].astype(str).str.len().mean()), 1),
        "avg_word_count": round(
            float(df["text"].astype(str).str.split().str.len().mean()), 1
        ),
    }
