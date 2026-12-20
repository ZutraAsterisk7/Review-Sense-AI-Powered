"""Unit and integration tests for Stage 2 bilingual text preprocessing, language ID, and EDA."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from config.settings import (
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    PREPROCESSED_DATASET_PATH,
)
from src.preprocessing import (
    SENTIMENT_SAFE_STOPWORDS,
    clean_review_base,
    detect_language,
    identify_language,
    normalize_for_tfidf,
    preprocess_review,
)


class TestBilingualCleanerAndNormalizer(unittest.TestCase):
    """Test noise removal, Malay reduplications, elongation, contractions, and slang."""

    def test_strips_urls_mentions_rt_and_html_entities(self) -> None:
        raw = "RT @foodie_kl: Makanan &amp; minuman dekat sini best! https://t.co/xyz123 #SedapGila"
        cleaned = clean_review_base(raw)
        self.assertNotIn("RT @", cleaned)
        self.assertNotIn("@foodie_kl", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("Makanan & minuman", cleaned)
        self.assertIn("SedapGila", cleaned)

    def test_expands_malay_numeral2_reduplications_safely(self) -> None:
        raw = "@user2 Makan ramai2 dekat sini memang betul2 sedap2!"
        cleaned = clean_review_base(raw)
        self.assertNotIn("user-user", cleaned)
        self.assertIn("ramai-ramai", cleaned)
        self.assertIn("betul-betul", cleaned)
        self.assertIn("sedap-sedap", cleaned)

    def test_smart_elongation_preserves_english_double_letters(self) -> None:
        raw = "The foood was goood, sweeeet dessert, tapi servis lambattt dan sedapppp!!!!"
        cleaned = clean_review_base(raw)
        self.assertIn("food", cleaned)
        self.assertIn("good", cleaned)
        self.assertIn("sweet", cleaned)
        self.assertIn("lambat", cleaned)
        self.assertIn("sedap!", cleaned)

    def test_malay_slang_and_english_contractions_preserve_negation(self) -> None:
        en_res = preprocess_review("The service wasn't good and I don't recommend it.")
        self.assertIn("was not good", en_res.clean_text_tfidf)
        self.assertIn("do not recommend", en_res.clean_text_tfidf)

        ms_res = preprocess_review("Mknn kt kdai ni x sdp langsung, hrga mhl tp svs lmbt!")
        self.assertEqual(
            ms_res.clean_text_tfidf,
            "makanan dekat kedai ini tidak sedap langsung harga mahal tetapi servis lambat",
        )

    def test_sentiment_safe_stopwords_keep_negations_and_contrast(self) -> None:
        for critical_word in ("not", "no", "never", "tidak", "bukan", "belum", "jangan", "but", "tetapi", "sangat", "very"):
            self.assertNotIn(critical_word, SENTIMENT_SAFE_STOPWORDS)

        filtered = normalize_for_tfidf(
            "Makanan di kedai ini tidak sedap tetapi harga sangat murah",
            remove_stopwords=True,
        )
        self.assertIn("tidak sedap", filtered)
        self.assertIn("tetapi", filtered)
        self.assertIn("sangat murah", filtered)


class TestLanguageIdentification(unittest.TestCase):
    """Test deterministic EN, BM, and Mixed (Manglish) language detection."""

    def test_identifies_english(self) -> None:
        res = identify_language("The food was delicious and the waiter was very friendly.")
        self.assertEqual(res.language, "en")
        self.assertGreater(res.confidence, 0.8)

    def test_identifies_bahasa_melayu_formal_and_slang(self) -> None:
        self.assertEqual(
            detect_language("Makanan di restoran ini sangat sedap dan harganya berpatutan."),
            "ms",
        )
        self.assertEqual(
            detect_language("xde lauk langsung kt kedai ni, pekerja sombong gila"),
            "ms",
        )

    def test_identifies_code_switched_mixed_manglish(self) -> None:
        res = identify_language(
            "Nasi lemak memang sedap gila tapi the service was very slow and overpriced."
        )
        self.assertEqual(res.language, "mixed")
        self.assertGreaterEqual(res.en_score, 2.0)
        self.assertGreaterEqual(res.ms_score, 2.0)


class TestStage2OutputsOnDisk(unittest.TestCase):
    """Verify generated Stage 2 preprocessed dataset and EDA artifacts."""

    def test_preprocessed_dataset_and_eda_exist(self) -> None:
        self.assertTrue(PREPROCESSED_DATASET_PATH.exists())
        self.assertTrue(EDA_SUMMARY_PATH.exists())
        self.assertTrue(EDA_REPORT_PATH.exists())

        df = pd.read_csv(PREPROCESSED_DATASET_PATH)
        self.assertGreater(len(df), 12000)
        for col in (
            "clean_text_transformer",
            "clean_text_tfidf",
            "language_confidence",
            "token_count",
        ):
            self.assertIn(col, df.columns)
            self.assertEqual(int(df[col].isna().sum()), 0)

        # Ensure URLs were removed from clean_text_tfidf
        url_remnants = int(
            df["clean_text_tfidf"].astype(str).str.contains(r"https?://", regex=True).sum()
        )
        self.assertEqual(url_remnants, 0)

        summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(summary["total_preprocessed_rows"], len(df))
        self.assertEqual(set(summary["by_language"].keys()), {"en", "ms", "mixed"})


if __name__ == "__main__":
    unittest.main()
