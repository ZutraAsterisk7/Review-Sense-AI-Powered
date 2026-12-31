"""Unit and UI build tests for the streamlined Gradio ReviewSense AI portal."""

from __future__ import annotations

import json
import unittest

from config.settings import EDA_SUMMARY_PATH, MODEL_METRICS_PATH
from src.nlp import ReviewSenseAnalyzer
from src.nlp.aspect_sentiment import (
    infer_aspect_sentiments,
    split_into_discourse_clauses,
)
from src.nlp.assistant_engine import (
    STARTER_SUGGESTIONS,
    AssistantContext,
    answer_assistant_query,
    detect_navigation_target,
)
from src.ui.batch import (
    analyze_dataframe_reviews,
    build_sample_demo_dataframe,
    summarize_batch_results,
)
from src.ui.gradio_ui import (
    build_confusion_matrix_figure,
    build_gradio_app,
    build_model_comparison_figure,
)


def _load_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class TestStage4BatchAnalytics(unittest.TestCase):
    """Batch CSV DataFrame inference and restaurant KPI summarization."""

    def test_sample_demo_batch_analysis_and_summary(self) -> None:
        sample_df = build_sample_demo_dataframe()
        self.assertEqual(len(sample_df), 10)

        analyzer = ReviewSenseAnalyzer(backend="tfidf_logreg")
        analyzed = analyze_dataframe_reviews(
            df=sample_df, text_column="review_text", analyzer=analyzer
        )
        self.assertEqual(len(analyzed), 10)
        for expected_col in (
            "detected_language",
            "predicted_sentiment",
            "sentiment_confidence",
            "detected_aspects",
            "aspect_food",
            "aspect_service",
            "aspect_price",
            "aspect_ambiance",
        ):
            self.assertIn(expected_col, analyzed.columns)

        summary = summarize_batch_results(analyzed)
        self.assertEqual(summary["total_reviews"], 10)
        self.assertGreater(summary["positive_count"], 0)
        self.assertGreater(summary["negative_count"], 0)
        self.assertIn("en", summary["by_language"])
        self.assertIn("ms", summary["by_language"])


class TestAspectLevelSentiment(unittest.TestCase):
    """Clause-level aspect sentiment uses real trained-model outputs."""

    def test_clause_splitting_on_contrast_markers(self) -> None:
        self.assertEqual(
            split_into_discourse_clauses(
                "The food was delicious, but the service was terrible."
            ),
            ["The food was delicious", "the service was terrible"],
        )
        self.assertEqual(
            len(split_into_discourse_clauses("Makanan sedap tapi servis lambat")), 2
        )

    def test_contrastive_review_yields_opposite_aspect_polarities(self) -> None:
        for backend in ("xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm"):
            with self.subTest(backend=backend):
                analyzer = ReviewSenseAnalyzer(backend=backend)
                res = analyzer.analyze(
                    "The food was delicious, but the service was terrible."
                )
                details = {d.aspect: d for d in infer_aspect_sentiments(res, analyzer)}
                self.assertTrue(details["food"].mentioned)
                self.assertTrue(details["service"].mentioned)
                self.assertEqual(details["food"].sentiment, "positive")
                self.assertEqual(details["service"].sentiment, "negative")
                self.assertFalse(details["price"].mentioned)
                self.assertIsNone(details["price"].sentiment)


class TestGroundedAssistant(unittest.TestCase):
    """The assistant handles 9+ common queries and never invents insights."""

    def _ctx(self, **overrides):
        base = dict(
            eda_summary=_load_json(EDA_SUMMARY_PATH),
            eval_metrics=_load_json(MODEL_METRICS_PATH),
            active_backend="tfidf_logreg",
            aspect_threshold=0.5,
        )
        base.update(overrides)
        return AssistantContext(**base)

    def test_has_exactly_10_common_questions_and_keyword_answers(self) -> None:
        self.assertEqual(len(STARTER_SUGGESTIONS), 10)
        ctx = self._ctx()
        for q in STARTER_SUGGESTIONS.values():
            reply = answer_assistant_query(q, ctx)
            self.assertTrue(len(reply.answer_markdown) > 20)
            self.assertIsNone(reply.navigate_to)

    def test_navigation_triggers_strictly_on_navigate_or_redirect_only(self) -> None:
        # Must trigger ONLY on 'navigate' or 'redirect'
        self.assertEqual(detect_navigation_target("navigate to live analyzer"), "live")
        self.assertEqual(detect_navigation_target("Please redirect me to Batch CSV"), "batch")
        self.assertEqual(detect_navigation_target("navigate to about & models"), "about")
        self.assertEqual(detect_navigation_target("redirect to home"), "home")

        # Must NOT trigger without the words 'navigate' or 'redirect'
        self.assertIsNone(detect_navigation_target("go to live analyzer"))
        self.assertIsNone(detect_navigation_target("open batch csv"))
        self.assertIsNone(detect_navigation_target("show me about & models"))
        self.assertIsNone(detect_navigation_target("Which model is best?"))

        # Verify end-to-end AssistantReply sets navigate_to cleanly
        nav_reply = answer_assistant_query("redirect to Live Analyzer", self._ctx())
        self.assertEqual(nav_reply.navigate_to, "live")
        non_nav_reply = answer_assistant_query("go to Live Analyzer", self._ctx())
        self.assertIsNone(non_nav_reply.navigate_to)

    def test_refuses_to_invent_when_nothing_analyzed(self) -> None:
        reply = answer_assistant_query("Summarize my analyzed reviews", self._ctx())
        self.assertIn(
            "No individual review or batch CSV has been analyzed",
            reply.answer_markdown,
        )

    def test_reports_actual_metrics_and_redirects_to_about(self) -> None:
        reply = answer_assistant_query("Which model is best?", self._ctx())
        self.assertIn("Macro-F1", reply.answer_markdown)
        self.assertTrue(
            "xlm_roberta" in reply.answer_markdown or "distilmbert" in reply.answer_markdown
        )
        page_keys = [p[0] for p in reply.recommended_pages]
        self.assertIn("about", page_keys)

    def test_inline_analyze_runs_real_model(self) -> None:
        analyzer = ReviewSenseAnalyzer(backend="tfidf_logreg")
        reply = answer_assistant_query(
            "Analyze: The food was delicious, but the service was terrible.",
            self._ctx(),
            analyzer=analyzer,
        )
        self.assertIn("Live inference result", reply.answer_markdown)
        self.assertIn("**Food**: `Positive`", reply.answer_markdown)
        self.assertIn("**Service**: `Negative`", reply.answer_markdown)


class TestGradioPortalBuild(unittest.TestCase):
    """Verify the streamlined Gradio portal and charts construct cleanly."""

    def test_gradio_blocks_builds_cleanly(self) -> None:
        demo = build_gradio_app()
        self.assertIsNotNone(demo)
        self.assertEqual(demo.title, "ReviewSense AI — Bilingual Restaurant Review NLP")

    def test_matplotlib_figures_render(self) -> None:
        metrics = _load_json(MODEL_METRICS_PATH)
        fig_cmp = build_model_comparison_figure(metrics)
        fig_cm = build_confusion_matrix_figure(metrics)
        self.assertEqual(len(fig_cmp.axes), 1)
        self.assertGreaterEqual(len(fig_cm.axes), 1)


if __name__ == "__main__":
    unittest.main()
