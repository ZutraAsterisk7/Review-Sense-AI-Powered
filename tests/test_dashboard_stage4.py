"""Unit and headless UI tests for the redesigned 7-page ReviewSense AI SaaS dashboard."""

from __future__ import annotations

import unittest

from config.settings import BASE_DIR
from src.nlp import ReviewSenseAnalyzer
from src.nlp.aspect_sentiment import (
    infer_aspect_sentiments,
    split_into_discourse_clauses,
)
from src.nlp.assistant_engine import AssistantContext, answer_assistant_query
from src.ui.batch import (
    analyze_dataframe_reviews,
    build_sample_demo_dataframe,
    summarize_batch_results,
)
from src.ui.state import load_eda_summary, load_eval_metrics

APP_PATH = str(BASE_DIR / "app.py")
ALL_PAGES = (
    "app_pages/home.py",
    "app_pages/live_analyzer.py",
    "app_pages/batch_analyzer.py",
    "app_pages/insights.py",
    "app_pages/benchmark.py",
    "app_pages/assistant.py",
    "app_pages/methodology.py",
)


class TestStage4BatchAnalytics(unittest.TestCase):
    """Batch CSV DataFrame inference and restaurant KPI summarization (preserved API)."""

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
    """The assistant must never invent session insights."""

    def _ctx(self, **overrides):
        base = dict(
            eda_summary=load_eda_summary(),
            eval_metrics=load_eval_metrics(),
            active_backend="tfidf_logreg",
            aspect_threshold=0.5,
        )
        base.update(overrides)
        return AssistantContext(**base)

    def test_refuses_to_invent_when_nothing_analyzed(self) -> None:
        reply = answer_assistant_query("Summarize my analyzed reviews", self._ctx())
        self.assertIn(
            "No individual review or batch CSV has been analyzed",
            reply.answer_markdown,
        )

    def test_reports_actual_metrics(self) -> None:
        reply = answer_assistant_query("Which model is best?", self._ctx())
        self.assertIn("Macro-F1", reply.answer_markdown)
        self.assertTrue(
            "xlm_roberta" in reply.answer_markdown or "distilmbert" in reply.answer_markdown
        )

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


class TestStreamlitSaaSDashboardHeadless(unittest.TestCase):
    """Render every navigation section in Streamlit's official headless AppTest."""

    @classmethod
    def setUpClass(cls) -> None:
        from streamlit.testing.v1 import AppTest

        cls.AppTest = AppTest

    def _fresh_app(self):
        at = self.AppTest.from_file(APP_PATH, default_timeout=180)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Home raised: {at.exception}")
        return at

    def test_every_page_renders_without_exception(self) -> None:
        at = self._fresh_app()
        for page in ALL_PAGES:
            with self.subTest(page=page):
                at.switch_page(page).run()
                self.assertEqual(
                    len(at.exception), 0, f"{page} raised: {at.exception}"
                )

    def test_live_analyzer_structured_results_and_model_comparison(self) -> None:
        at = self._fresh_app()
        at.switch_page("app_pages/live_analyzer.py").run()
        at.text_area(key="live_review_text").set_value(
            "The food was delicious, but the service was terrible."
        ).run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")

        labels = {m.label: m.value for m in at.metric}
        self.assertIn("Overall sentiment", labels)
        self.assertIn("Detected language", labels)
        self.assertEqual(labels["Detected language"], "English")

        # st.badge emits markdown badge tokens; verify both rendered markdown and session payload
        all_md = " ".join(m.value for m in at.markdown)
        self.assertIn("Food: Positive", all_md)
        self.assertIn("Service: Negative", all_md)

        live_payload = at.session_state["last_live_payload"]
        aspect_map = {a["aspect"]: a for a in live_payload["aspects"]}
        self.assertEqual(aspect_map["food"]["sentiment"], "positive")
        self.assertEqual(aspect_map["service"]["sentiment"], "negative")

        # Toggle all-model comparison table (3 or 4 available backends)
        at.toggle(key="live_compare_models_toggle").set_value(True).run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertGreaterEqual(len(at.dataframe[0].value), 3)

        # Malay slang review must also analyze cleanly
        at.text_area(key="live_review_text").set_value(
            "Mknn kt kdai ni x sdp langsung, meja kotor dan svs sgt lmbt!"
        ).run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        values = {m.label: m.value for m in at.metric}
        self.assertEqual(values["Overall sentiment"], "Negative")

    def test_batch_analyzer_custom_csv_upload_and_export(self) -> None:
        at = self._fresh_app()
        at.switch_page("app_pages/batch_analyzer.py").run()

        csv_bytes = (
            "id,review_text\n"
            '1,"The chicken satay was delicious and very affordable!"\n'
            '2,"Makanan tak sedap langsung dan servis pekerja sangat lambat."\n'
        ).encode("utf-8")
        at.file_uploader(key="batch_file_uploader").upload("custom_test.csv", csv_bytes).run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")

        at.button(key="batch_run_btn").click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        labels = {m.label: m.value for m in at.metric}
        self.assertEqual(labels.get("Reviews processed"), "2")
        self.assertIsNotNone(at.session_state["last_batch_payload"])
        download_labels = [str(b.proto.label) for b in at.get("download_button")]
        self.assertIn("Download analyzed CSV", download_labels)

    def test_assistant_answers_from_evidence(self) -> None:
        at = self._fresh_app()
        at.switch_page("app_pages/assistant.py").run()
        at.chat_input[0].set_value("Which model performs best?").run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        history = at.session_state["assistant_messages"]
        self.assertEqual(history[-1]["role"], "assistant")
        self.assertIn("XLM-RoBERTa", history[-1]["content"])
        self.assertIn("DistilmBERT", history[-1]["content"])


if __name__ == "__main__":
    unittest.main()
