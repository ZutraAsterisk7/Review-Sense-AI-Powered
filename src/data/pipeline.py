"""Stage 1 dataset acquisition, unification, and stratified splitting pipeline.

Combines up to five open public English, Bahasa Melayu, and Manglish sources:
1. SemEval-2014 Restaurant ABSA (`semeval_2014_restaurants`)
2. Yelp Restaurant-Filtered Reviews (`yelp_review_full`)
3. Malaya Multilingual Sentiments (`multilingual_sentiments_malay`)
4. Malaysia Google Maps Restaurant Reviews (`malaysia_google_reviews`, 10 Malaysian cities)
5. Malaysia TripAdvisor Restaurant Reviews (`malaysia_tripadvisor_reviews`, 10 Malaysian cities)

Maps all records into the unified 12-column ReviewSense AI schema, deduplicates
normalized texts to prevent leakage, preserves deterministic stratified splits,
validates strictly, and saves to `data/processed/`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import requests

from config.settings import (
    DATASET_SUMMARY_PATH,
    RAW_DATA_DIR,
    SENTIMENT_TO_ID,
    UNIFIED_DATASET_COLUMNS,
    UNIFIED_DATASET_PATH,
)
from src.data.schema import (
    compute_dataset_summary,
    normalize_for_dedup,
    validate_unified_dataframe,
)
from src.data.tagging import (
    classify_language_code,
    detect_aspects_lexicon,
    is_english_restaurant_review,
    map_semeval_aspect_terms,
)
from src.preprocessing.language_id import detect_language

# Verified open Hugging Face Parquet URLs
SEMEVAL_TRAIN_URL = (
    "https://huggingface.co/api/datasets/tomaarsen/setfit-absa-semeval-restaurants"
    "/parquet/default/train/0.parquet"
)
YELP_TEST_URL = (
    "https://huggingface.co/api/datasets/Yelp/yelp_review_full"
    "/parquet/yelp_review_full/test/0.parquet"
)
MALAY_PARQUET_URLS: dict[str, str] = {
    "train": (
        "https://huggingface.co/datasets/tyqiangz/multilingual-sentiments"
        "/resolve/refs%2Fconvert%2Fparquet/malay/train/0000.parquet"
    ),
    "validation": (
        "https://huggingface.co/datasets/tyqiangz/multilingual-sentiments"
        "/resolve/refs%2Fconvert%2Fparquet/malay/validation/0000.parquet"
    ),
    "test": (
        "https://huggingface.co/datasets/tyqiangz/multilingual-sentiments"
        "/resolve/refs%2Fconvert%2Fparquet/malay/test/0000.parquet"
    ),
}

_URL_ONLY_RE = re.compile(r"^(?:https?://\S+\s*)+$", flags=re.IGNORECASE)
_RATING_NUM_RE = re.compile(r"([1-5](?:\.\d+)?)")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_NON_SPACE_WORD_RE = re.compile(r"[^\s\W_]", flags=re.UNICODE)


def download_if_missing(url: str, destination: Path, timeout: int = 90) -> Path:
    """Download a file to `destination` if it is not already cached locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def _extract_hf_label_names(parquet_path: Path) -> list[str] | None:
    """Read Hugging Face ClassLabel names from Parquet schema metadata if present."""
    schema = pq.read_schema(parquet_path)
    if not schema.metadata or b"huggingface" not in schema.metadata:
        return None
    hf_meta = json.loads(schema.metadata[b"huggingface"].decode("utf-8"))
    label_info = hf_meta.get("info", {}).get("features", {}).get("label", {})
    names = label_info.get("names")
    return list(names) if isinstance(names, list) else None


def _rating_to_sentiment(raw_rating: Any) -> str | None:
    """Map a 1..5 star rating value or string ('Rated 4.0 out of 5,') to 3-class sentiment."""
    if pd.isna(raw_rating):
        return None
    match = _RATING_NUM_RE.search(str(raw_rating))
    if not match:
        return None
    val = float(match.group(1))
    if val <= 2.5:
        return "negative"
    if val < 3.5:
        return "neutral"
    return "positive"


def _is_primarily_latin_script(text: str, min_ratio: float = 0.75) -> bool:
    """Ensure review is Latin-script (English/Bahasa Melayu), filtering out CJK/Arabic scripts."""
    letters = _NON_SPACE_WORD_RE.findall(text)
    if len(letters) < 6:
        return False
    latin_count = len(_LATIN_ALPHA_RE.findall(text))
    return (latin_count / len(letters)) >= min_ratio


def _extract_clean_google_review_text(raw_review: Any) -> str | None:
    """Unwrap Google Maps `…More` truncation and `(Original)` untranslated Malay/English text."""
    if pd.isna(raw_review):
        return None
    text = str(raw_review).strip()
    if not text:
        return None

    # Google Maps scraping repeats the preview snippet before '…More'
    if "…More" in text:
        text = text.split("…More", 1)[1].strip()
    elif "...More" in text:
        text = text.split("...More", 1)[1].strip()

    # If Google auto-translated the review, take the authentic '(Original)' text
    if "(Original)" in text:
        text = text.split("(Original)", 1)[1].strip()
    elif "(Translated by Google)" in text:
        # Missing original block -> discard machine-translated English artifact
        return None

    text = re.sub(r"\s+", " ", text).strip()
    if not (25 <= len(text) <= 650):
        return None
    if not _is_primarily_latin_script(text):
        return None
    return text


def load_semeval_restaurants(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and aggregate SemEval-2014 English restaurant sentences and human aspects."""
    parquet_path = download_if_missing(
        SEMEVAL_TRAIN_URL, raw_dir / "semeval_2014_restaurants_train.parquet"
    )
    raw_df = pd.read_parquet(parquet_path)

    records: list[dict[str, Any]] = []
    for idx, (text, group) in enumerate(raw_df.groupby("text", sort=False), start=1):
        clean_text = str(text).strip()
        if not clean_text:
            continue

        spans = [str(s).strip() for s in group["span"].tolist() if str(s).strip()]
        labels = [
            str(lbl).strip().lower()
            for lbl in group["label"].tolist()
            if str(lbl).strip()
        ]

        non_conflict = [lbl for lbl in labels if lbl in SENTIMENT_TO_ID]
        if not non_conflict:
            sentiment = "neutral"
        else:
            unique_polarities = set(non_conflict)
            if unique_polarities == {"positive"}:
                sentiment = "positive"
            elif unique_polarities == {"negative"}:
                sentiment = "negative"
            else:
                sentiment = "neutral"

        aspects = map_semeval_aspect_terms(spans)
        if spans and sum(aspects.values()) == 0:
            aspects["aspect_food"] = 1

        records.append(
            {
                "review_id": f"semeval_{idx:05d}",
                "text": clean_text,
                "language": classify_language_code(clean_text, default_lang="en"),
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                **aspects,
                "aspect_label_source": "human_annotated",
                "source_dataset": "semeval_2014_restaurants",
            }
        )

    return pd.DataFrame(records)


def load_yelp_restaurants(
    raw_dir: Path = RAW_DATA_DIR,
    per_class_limit: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Load restaurant-filtered English reviews from Yelp 5-star dataset."""
    parquet_path = download_if_missing(
        YELP_TEST_URL, raw_dir / "yelp_review_full_test.parquet", timeout=120
    )

    label_names = _extract_hf_label_names(parquet_path)
    if label_names is not None:
        expected_yelp = ["1 star", "2 star", "3 stars", "4 stars", "5 stars"]
        if label_names != expected_yelp:
            raise ValueError(f"Unexpected Yelp label metadata: {label_names}")

    raw_df = pd.read_parquet(parquet_path)
    star_to_sentiment = {
        0: "negative",
        1: "negative",
        2: "neutral",
        3: "positive",
        4: "positive",
    }

    raw_df["text"] = raw_df["text"].astype(str).str.replace(r"\\n", " ", regex=True).str.strip()
    lengths = raw_df["text"].str.len()
    filtered = raw_df[(lengths >= 30) & (lengths <= 650)].copy()
    filtered = filtered[filtered["text"].map(is_english_restaurant_review)].copy()
    filtered["sentiment"] = filtered["label"].map(star_to_sentiment)
    filtered = filtered.dropna(subset=["sentiment"])

    sampled_parts: list[pd.DataFrame] = []
    for sentiment_name in ("negative", "neutral", "positive"):
        subset = filtered[filtered["sentiment"] == sentiment_name]
        take_n = min(len(subset), per_class_limit)
        sampled_parts.append(subset.sample(n=take_n, random_state=seed))

    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled_df.itertuples(index=False), start=1):
        clean_text = str(row.text).strip()
        sentiment = str(row.sentiment)
        aspects = detect_aspects_lexicon(clean_text)
        records.append(
            {
                "review_id": f"yelp_{idx:05d}",
                "text": clean_text,
                "language": classify_language_code(clean_text, default_lang="en"),
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                **aspects,
                "aspect_label_source": "lexicon_weak",
                "source_dataset": "yelp_review_full",
            }
        )

    return pd.DataFrame(records)


def load_semeval_aspect_sentiment(
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """
    Build a separate aspect-level sentiment dataset from SemEval annotations.

    Preserves original aspect terms and sentiment labels while excluding
    ambiguous mappings, duplicate annotations, and inconsistent labels.
    """

    parquet_path = download_if_missing(
        SEMEVAL_TRAIN_URL,
        raw_dir / "semeval_2014_restaurants_train.parquet",
    )

    raw_df = pd.read_parquet(parquet_path)

    # Normalize annotation fields.
    raw_df["text"] = raw_df["text"].astype(str).str.strip()
    raw_df["span"] = raw_df["span"].astype(str).str.strip()
    raw_df["label"] = (
        raw_df["label"].astype(str).str.strip().str.lower()
    )

    raw_df = raw_df[
        (raw_df["text"] != "")
        & (raw_df["span"] != "")
    ].copy()

    # Remove exact duplicate annotation rows.
    raw_df = raw_df.drop_duplicates(
        subset=["text", "span", "label", "ordinal"]
    ).copy()

    # Map each original aspect term.
    def get_single_category(span: str) -> str | None:
        mapped = map_semeval_aspect_terms([span])

        categories = [
            category
            for category, value in mapped.items()
            if value == 1
        ]

        # Exclude unmapped and multi-category annotations.
        if len(categories) != 1:
            return None

        return categories[0].replace("aspect_", "")

    raw_df["aspect_category"] = raw_df["span"].apply(
        get_single_category
    )

    raw_df = raw_df[
        raw_df["aspect_category"].notna()
    ].copy()

    # Group annotations by review and canonical aspect category.
    records: list[dict[str, Any]] = []

    grouped = raw_df.groupby(
        ["text", "aspect_category"],
        sort=False,
    )

    for (text, category), group in grouped:

        labels = set(group["label"].tolist())

        # Exclude explicit conflict labels.
        if "conflict" in labels:
            continue

        # Keep only groups with exactly one distinct polarity.
        if len(labels) != 1:
            continue

        sentiment = next(iter(labels))

        if sentiment not in SENTIMENT_TO_ID:
            continue

        # Preserve all unique original annotated aspect terms.
        aspect_terms = list(
            dict.fromkeys(group["span"].tolist())
        )

        records.append(
            {
                "text": text,
                "aspect_category": category,
                "aspect_term": " | ".join(aspect_terms),
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                "source_dataset": "semeval_2014_restaurants",
            }
        )

    result = pd.DataFrame(
        records,
        columns=[
            "text",
            "aspect_category",
            "aspect_term",
            "sentiment",
            "sentiment_id",
            "source_dataset",
        ],
    )

    return result



def load_malay_sentiments(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load Bahasa Melayu & code-switched Malaysian 3-class sentiment records."""
    frames: list[pd.DataFrame] = []
    expected_malay_labels = ["positive", "neutral", "negative"]

    for split_name, url in MALAY_PARQUET_URLS.items():
        parquet_path = download_if_missing(
            url, raw_dir / f"multilingual_sentiments_malay_{split_name}.parquet"
        )
        label_names = _extract_hf_label_names(parquet_path)
        if label_names is not None and label_names != expected_malay_labels:
            raise ValueError(f"Unexpected Malay dataset label metadata: {label_names}")
        frames.append(pd.read_parquet(parquet_path))

    raw_df = pd.concat(frames, ignore_index=True)
    malay_id_to_sentiment = {0: "positive", 1: "neutral", 2: "negative"}

    records: list[dict[str, Any]] = []
    counter = 0
    for row in raw_df.itertuples(index=False):
        clean_text = str(row.text).strip()
        if len(clean_text) < 10 or _URL_ONLY_RE.match(clean_text):
            continue
        sentiment = malay_id_to_sentiment.get(int(row.label))
        if sentiment is None:
            continue

        counter += 1
        aspects = detect_aspects_lexicon(clean_text)
        lang_code = classify_language_code(clean_text, default_lang="ms")
        records.append(
            {
                "review_id": f"malay_{counter:05d}",
                "text": clean_text,
                "language": lang_code,
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                **aspects,
                "aspect_label_source": "lexicon_weak",
                "source_dataset": "multilingual_sentiments_malay",
            }
        )

    return pd.DataFrame(records)


def _locate_malaysia_archive_root(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    """Find extracted Malaysia Restaurant Review Datasets directory under `data/raw/`."""
    candidates = [
        raw_dir / "archive" / "Malaysia Restaurant Review Datasets",
        raw_dir / "Malaysia Restaurant Review Datasets",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_malaysia_google_reviews(
    raw_dir: Path = RAW_DATA_DIR,
    en_per_class_limit: int = 1800,
    ms_max_per_class: int = 2500,
    seed: int = 42,
) -> pd.DataFrame:
    """Load real Malaysian Google Maps restaurant reviews (Bahasa Melayu, Manglish, and English).

    Reads raw regional `GoogleReview_*.csv` files first so authentic `(Original)` Bahasa
    Melayu & Manglish reviews are preserved instead of Google's English auto-translation.
    """
    archive_root = _locate_malaysia_archive_root(raw_dir)
    if archive_root is None:
        return pd.DataFrame()

    raw_google_dir = archive_root / "data" / "review" / "GoogleReview"
    raw_files = sorted(raw_google_dir.glob("*.csv")) if raw_google_dir.exists() else []

    if raw_files:
        raw_df = pd.concat([pd.read_csv(f) for f in raw_files], ignore_index=True)
    else:
        cleaned_csv = archive_root / "data_cleaned" / "GoogleReview_data_cleaned.csv"
        if not cleaned_csv.exists():
            return pd.DataFrame()
        raw_df = pd.read_csv(cleaned_csv)

    raw_df["clean_review"] = raw_df["Review"].map(_extract_clean_google_review_text)
    raw_df["sentiment"] = raw_df["Rating"].map(_rating_to_sentiment)
    valid = raw_df.dropna(subset=["clean_review", "sentiment"]).copy()
    valid["_norm"] = valid["clean_review"].map(normalize_for_dedup)
    valid = valid.drop_duplicates(subset=["_norm"], keep="first")

    valid["lang"] = valid["clean_review"].map(lambda s: detect_language(s, fallback="en"))

    # Keep ALL authentic Bahasa Melayu & Manglish restaurant reviews (capped gently per class for balance)
    ms_mixed = valid[valid["lang"].isin(["ms", "mixed"])]
    en_only = valid[valid["lang"] == "en"]

    chosen_parts: list[pd.DataFrame] = []
    for s_name in ("negative", "neutral", "positive"):
        sub_ms = ms_mixed[ms_mixed["sentiment"] == s_name]
        if len(sub_ms) > ms_max_per_class:
            sub_ms = sub_ms.sample(n=ms_max_per_class, random_state=seed)
        chosen_parts.append(sub_ms)

        sub_en = en_only[en_only["sentiment"] == s_name]
        take_en = min(len(sub_en), en_per_class_limit)
        if take_en > 0:
            chosen_parts.append(sub_en.sample(n=take_en, random_state=seed))

    selected = pd.concat(chosen_parts, ignore_index=True)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(selected.itertuples(index=False), start=1):
        text_val = str(row.clean_review).strip()
        sentiment = str(row.sentiment)
        aspects = detect_aspects_lexicon(text_val)
        records.append(
            {
                "review_id": f"mygoogle_{idx:05d}",
                "text": text_val,
                "language": str(row.lang),
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                **aspects,
                "aspect_label_source": "lexicon_weak",
                "source_dataset": "malaysia_google_reviews",
            }
        )

    return pd.DataFrame(records)


def load_malaysia_tripadvisor_reviews(
    raw_dir: Path = RAW_DATA_DIR,
    en_per_class_limit: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Load real Malaysian TripAdvisor restaurant reviews across 10 Malaysian regions."""
    archive_root = _locate_malaysia_archive_root(raw_dir)
    if archive_root is None:
        return pd.DataFrame()

    ta_csv = archive_root / "data_cleaned" / "TripAdvisor_data_cleaned.csv"
    if not ta_csv.exists():
        return pd.DataFrame()

    raw_df = pd.read_csv(ta_csv)
    raw_df["sentiment"] = raw_df["Rating"].map(_rating_to_sentiment)

    def _clean_ta(val: Any) -> str | None:
        if pd.isna(val):
            return None
        s = re.sub(r"\s+", " ", str(val)).strip()
        if not (25 <= len(s) <= 650):
            return None
        if not _is_primarily_latin_script(s):
            return None
        return s

    raw_df["clean_review"] = raw_df["Review"].map(_clean_ta)
    valid = raw_df.dropna(subset=["clean_review", "sentiment"]).copy()
    valid["_norm"] = valid["clean_review"].map(normalize_for_dedup)
    valid = valid.drop_duplicates(subset=["_norm"], keep="first")
    valid["lang"] = valid["clean_review"].map(lambda s: detect_language(s, fallback="en"))

    ms_mixed = valid[valid["lang"].isin(["ms", "mixed"])]
    en_only = valid[valid["lang"] == "en"]

    chosen_parts: list[pd.DataFrame] = [ms_mixed]
    for s_name in ("negative", "neutral", "positive"):
        sub_en = en_only[en_only["sentiment"] == s_name]
        take_en = min(len(sub_en), en_per_class_limit)
        if take_en > 0:
            chosen_parts.append(sub_en.sample(n=take_en, random_state=seed))

    selected = pd.concat(chosen_parts, ignore_index=True)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(selected.itertuples(index=False), start=1):
        text_val = str(row.clean_review).strip()
        sentiment = str(row.sentiment)
        aspects = detect_aspects_lexicon(text_val)
        records.append(
            {
                "review_id": f"mytripadv_{idx:05d}",
                "text": text_val,
                "language": str(row.lang),
                "sentiment": sentiment,
                "sentiment_id": SENTIMENT_TO_ID[sentiment],
                **aspects,
                "aspect_label_source": "lexicon_weak",
                "source_dataset": "malaysia_tripadvisor_reviews",
            }
        )

    return pd.DataFrame(records)


def assign_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign deterministic stratified train/val/test splits by (language, sentiment)."""
    rng = random.Random(seed)
    result = df.copy().reset_index(drop=True)
    splits = [""] * len(result)

    strata = result.groupby(["language", "sentiment"], sort=True).indices
    for _, idx_array in strata.items():
        indices = list(idx_array)
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))

        for pos in indices[:n_train]:
            splits[pos] = "train"
        for pos in indices[n_train : n_train + n_val]:
            splits[pos] = "val"
        for pos in indices[n_train + n_val :]:
            splits[pos] = "test"

    result["split"] = splits
    return result


def build_unified_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_csv: Path = UNIFIED_DATASET_PATH,
    summary_json: Path = DATASET_SUMMARY_PATH,
    yelp_per_class: int = 1500,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the end-to-end 5-source dataset unification and validation pipeline.

    Preserves the exact deterministic split partition of the original 3 sources
    before stratifying newly added Malaysia Google Reviews & TripAdvisor records,
    guaranteeing zero cross-split leakage across all saved and newly trained models.
    """
    semeval_df = load_semeval_restaurants(raw_dir=raw_dir)
    yelp_df = load_yelp_restaurants(
        raw_dir=raw_dir, per_class_limit=yelp_per_class, seed=seed
    )
    malay_df = load_malay_sentiments(raw_dir=raw_dir)

    # 1. Deduplicate and split the original 3-source foundation deterministically
    base_combined = pd.concat([semeval_df, yelp_df, malay_df], ignore_index=True)
    base_combined["_norm_text"] = base_combined["text"].map(normalize_for_dedup)
    base_combined = base_combined[base_combined["_norm_text"] != ""].copy()
    base_combined = base_combined.drop_duplicates(
        subset=["_norm_text"], keep="first"
    ).reset_index(drop=True)
    seen_norms = set(base_combined["_norm_text"].tolist())
    base_split = assign_stratified_splits(
        base_combined.drop(columns=["_norm_text"]), seed=seed
    )

    # 2. Load additional Malaysian restaurant datasets (Google Reviews + TripAdvisor)
    my_google_df = load_malaysia_google_reviews(raw_dir=raw_dir, seed=seed)
    my_ta_df = load_malaysia_tripadvisor_reviews(raw_dir=raw_dir, seed=seed)

    extra_frames = [f for f in (my_google_df, my_ta_df) if not f.empty]
    if extra_frames:
        extra_combined = pd.concat(extra_frames, ignore_index=True)
        extra_combined["_norm_text"] = extra_combined["text"].map(normalize_for_dedup)
        extra_combined = extra_combined[
            (extra_combined["_norm_text"] != "")
            & (~extra_combined["_norm_text"].isin(seen_norms))
        ].copy()
        extra_combined = extra_combined.drop_duplicates(
            subset=["_norm_text"], keep="first"
        ).reset_index(drop=True)
        extra_split = assign_stratified_splits(
            extra_combined.drop(columns=["_norm_text"]), seed=seed
        )
        unified = pd.concat([base_split, extra_split], ignore_index=True)
    else:
        unified = base_split

    unified = unified[list(UNIFIED_DATASET_COLUMNS)]

    # Validate strictly against unified schema (including zero cross-split leakage)
    errors = validate_unified_dataframe(unified)
    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Unified dataset failed schema validation:\n  - {joined}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    unified.to_csv(output_csv, index=False, encoding="utf-8")

    summary = compute_dataset_summary(unified)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return unified, summary
