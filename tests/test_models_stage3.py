"""Unit and integration tests for Stage 3 trained NLP models and ReviewSenseAnalyzer."""

from __future__ import annotations

import json
import unittest

from config.settings import (
    ASPECT_CLASSIFIER_PATH,
    LOGREG_SENTIMENT_PATH,
    MODEL_EVAL_REPORT_PATH,
    MODEL_METRICS_PATH,
    SVM_SENTIMENT_PATH,
    TRANSFORMER_SENTIMENT_DIR,
    XLMR_SENTIMENT_DIR,
)
from src.nlp import VALID_BACKENDS, ReviewSenseAnalyzer


class TestStage3ModelArtifacts(unittest.TestCase):
    """Verify all trained model files and evaluation metrics exist and meet quality bars."""

    def test_saved_model_artifacts_exist(self) -> None:
        self.assertTrue(LOGREG_SENTIMENT_PATH.exists())
        self.assertTrue(SVM_SENTIMENT_PATH.exists())
        self.assertTrue(ASPECT_CLASSIFIER_PATH.exists())
        self.assertTrue((TRANSFORMER_SENTIMENT_DIR / "config.json").exists())
        self.assertTrue((XLMR_SENTIMENT_DIR / "config.json").exists())
        self.assertTrue(MODEL_METRICS_PATH.exists())
        self.assertTrue(MODEL_EVAL_REPORT_PATH.exists())

    def test_evaluation_metrics_meet_quality_thresholds(self) -> None:
        metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(metrics["best_sentiment_model"], "xlm_roberta")

        for model_key in ("tfidf_logreg", "tfidf_svm", "distilmbert", "xlm_roberta"):
            self.assertIn(model_key, metrics["sentiment_models"])
            m = metrics["sentiment_models"][model_key]
            self.assertGreater(m["macro_f1"], 0.65, f"{model_key} Macro-F1 too low")
            self.assertGreater(m["accuracy"], 0.66, f"{model_key} Accuracy too low")
            self.assertIn("en", m["per_language"])
            self.assertIn("ms", m["per_language"])

        xlmr = metrics["sentiment_models"]["xlm_roberta"]
        self.assertGreater(xlmr["accuracy"], 0.75)
        self.assertGreater(xlmr["macro_f1"], 0.74)

        gold_aspect_f1 = metrics["aspect_model"]["human_annotated_semeval_test"]["macro_f1"]
        self.assertGreater(gold_aspect_f1, 0.70)


class TestReviewSenseAnalyzerEndToEnd(unittest.TestCase):
    """Verify live bilingual inference across English, Bahasa Melayu, and Manglish."""

    def test_all_backends_analyze_bilingual_reviews(self) -> None:
        samples = [
            (
                "The chicken satay was delicious and affordable, and the waiter was super friendly!",
                "en",
                "positive",
                {"food", "price", "service"},
            ),
            (
                "Makanan dekat kedai ni tak sedap langsung, meja kotor dan servis sangat lambat.",
                "ms",
                "negative",
                {"food", "ambiance", "service"},
            ),
            (
                "Nasi lemak memang sedap gila tapi the service was very slow and expensive.",
                "mixed",
                None,
                {"food", "service", "price"},
            ),
        ]

        for backend in VALID_BACKENDS:
            with self.subTest(backend=backend):
                analyzer = ReviewSenseAnalyzer(backend=backend)
                results = analyzer.analyze_batch([s[0] for s in samples])
                self.assertEqual(len(results), 3)

                for res, (_, expected_lang, expected_sent, expected_aspects) in zip(
                    results, samples
                ):
                    self.assertEqual(res.model_backend, backend)
                    self.assertEqual(res.language, expected_lang)
                    self.assertAlmostEqual(
                        sum(res.sentiment_probabilities.values()), 1.0, places=2
                    )
                    if expected_sent is not None:
                        self.assertEqual(res.sentiment, expected_sent)
                    # Check key aspects are detected
                    self.assertTrue(
                        expected_aspects.issubset(set(res.detected_aspects)),
                        f"Backend={backend} missed aspects: expected {expected_aspects}, got {res.detected_aspects}",
                    )

    def test_empty_input_raises_value_error(self) -> None:
        analyzer = ReviewSenseAnalyzer(backend="tfidf_logreg")
        with self.assertRaises(ValueError):
            analyzer.analyze("   ")


if __name__ == "__main__":
    unittest.main()
