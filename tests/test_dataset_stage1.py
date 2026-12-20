"""Unit and integration tests for Stage 1 bilingual dataset schema and pipeline."""

from __future__ import annotations

import unittest

import pandas as pd

from config.settings import (
    DATASET_SUMMARY_PATH,
    UNIFIED_DATASET_COLUMNS,
    UNIFIED_DATASET_PATH,
)
from src.data.schema import validate_unified_dataframe
from src.data.tagging import classify_language_code, detect_aspects_lexicon


class TestStage1SchemaAndTagging(unittest.TestCase):
    """Test schema validation rules, leakage detection, and bilingual tagging."""

    def _make_valid_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "review_id": "test_001",
                    "text": "The chicken rice was delicious and affordable.",
                    "language": "en",
                    "sentiment": "positive",
                    "sentiment_id": 2,
                    "aspect_food": 1,
                    "aspect_service": 0,
                    "aspect_price": 1,
                    "aspect_ambiance": 0,
                    "aspect_label_source": "human_annotated",
                    "source_dataset": "semeval_2014_restaurants",
                    "split": "train",
                },
                {
                    "review_id": "test_002",
                    "text": "Makanan sedap tapi layanan pekerja sangat lambat.",
                    "language": "ms",
                    "sentiment": "neutral",
                    "sentiment_id": 1,
                    "aspect_food": 1,
                    "aspect_service": 1,
                    "aspect_price": 0,
                    "aspect_ambiance": 0,
                    "aspect_label_source": "lexicon_weak",
                    "source_dataset": "multilingual_sentiments_malay",
                    "split": "test",
                },
            ]
        )[list(UNIFIED_DATASET_COLUMNS)]

    def test_valid_dataframe_passes(self) -> None:
        df = self._make_valid_df()
        self.assertEqual(validate_unified_dataframe(df), [])

    def test_detects_sentiment_id_mismatch(self) -> None:
        df = self._make_valid_df()
        df.loc[0, "sentiment_id"] = 0  # disagrees with 'positive' (2)
        errors = validate_unified_dataframe(df)
        self.assertTrue(any("disagree" in err for err in errors))

    def test_detects_cross_split_leakage(self) -> None:
        df = self._make_valid_df()
        df.loc[1, "text"] = "  the chicken rice was DELICIOUS and affordable. "
        errors = validate_unified_dataframe(df)
        self.assertTrue(any("leakage" in err.lower() for err in errors))

    def test_bilingual_aspect_lexicon(self) -> None:
        en_aspects = detect_aspects_lexicon("Delicious food, friendly waiter, clean table!")
        self.assertEqual(en_aspects["aspect_food"], 1)
        self.assertEqual(en_aspects["aspect_service"], 1)
        self.assertEqual(en_aspects["aspect_price"], 0)
        self.assertEqual(en_aspects["aspect_ambiance"], 1)

        ms_aspects = detect_aspects_lexicon("Nasi lemak sangat sedap dan harga murah berbaloi.")
        self.assertEqual(ms_aspects["aspect_food"], 1)
        self.assertEqual(ms_aspects["aspect_price"], 1)
        self.assertEqual(ms_aspects["aspect_service"], 0)

    def test_language_classification_en_ms_mixed(self) -> None:
        self.assertEqual(
            classify_language_code("The food and service at this place were great.", "en"),
            "en",
        )
        self.assertEqual(
            classify_language_code("Makanan dekat kedai ini memang sangat sedap dan murah.", "ms"),
            "ms",
        )
        self.assertEqual(
            classify_language_code(
                "Makanan dekat kedai ini sedap tapi the service was very slow.", "ms"
            ),
            "mixed",
        )


class TestBuiltUnifiedDataset(unittest.TestCase):
    """Verify the generated unified bilingual dataset file on disk."""

    def test_unified_dataset_exists_and_is_valid(self) -> None:
        self.assertTrue(
            UNIFIED_DATASET_PATH.exists(),
            f"Unified dataset missing at {UNIFIED_DATASET_PATH}",
        )
        self.assertTrue(
            DATASET_SUMMARY_PATH.exists(),
            f"Dataset summary missing at {DATASET_SUMMARY_PATH}",
        )

        df = pd.read_csv(UNIFIED_DATASET_PATH)
        errors = validate_unified_dataframe(df)
        self.assertEqual(errors, [], f"Schema validation errors: {errors}")

        # Verify expected coverage across languages, sentiments, sources, and splits
        self.assertEqual(set(df["sentiment"].unique()), {"negative", "neutral", "positive"})
        self.assertEqual(set(df["split"].unique()), {"train", "val", "test"})
        self.assertTrue({"en", "ms"}.issubset(set(df["language"].unique())))
        self.assertEqual(
            set(df["aspect_label_source"].unique()),
            {"human_annotated", "lexicon_weak"},
        )
        self.assertGreater(len(df), 5000)


if __name__ == "__main__":
    unittest.main()
