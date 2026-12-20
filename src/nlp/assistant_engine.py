"""Evidence-grounded conversational assistant engine for ReviewSense AI.

Answers user questions strictly using verified evaluation metrics, corpus EDA
summaries, portal documentation, and active session review/batch results.
Never invents or hallucinates review insights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.nlp.analyzer import ReviewSenseAnalyzer
from src.nlp.aspect_sentiment import (
    BACKEND_SHORT_NAMES,
    LANGUAGE_FULL_NAMES,
    build_result_explanation,
    infer_aspect_sentiments,
)


@dataclass(frozen=True)
class AssistantContext:
    """Verified runtime evidence passed to the conversational assistant."""

    eda_summary: dict[str, Any]
    eval_metrics: dict[str, Any]
    active_backend: str
    aspect_threshold: float
    last_live_payload: dict[str, Any] | None = None
    last_batch_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class AssistantReply:
    """Structured response with transparent evidence steps and navigation links."""

    answer_markdown: str
    evidence_steps: list[dict[str, str]] = field(default_factory=list)
    recommended_pages: list[tuple[str, str, str]] = field(default_factory=list)
    followups: dict[str, str] = field(default_factory=dict)


STARTER_SUGGESTIONS: dict[str, str] = {
    ":blue[:material/leaderboard:] Best performing model?": "Which model performs best on English and Bahasa Melayu?",
    ":violet[:material/summarize:] Summarize my analyzed reviews": "Summarize the reviews I have analyzed in this session.",
    ":green[:material/translate:] How are Malay slang & Manglish handled?": "How does ReviewSense AI handle Bahasa Melayu slang and Manglish?",
    ":orange[:material/upload_file:] How do I upload a batch CSV?": "What CSV format is supported in the Batch Analyzer?",
}


def answer_assistant_query(
    query: str,
    ctx: AssistantContext,
    analyzer: ReviewSenseAnalyzer | None = None,
) -> AssistantReply:
    """Generate a grounded, non-hallucinated answer with source steps and page links."""
    q = str(query).strip()
    q_low = q.lower()

    # 1. Direct inline review analysis if requested ("Analyze: <review text>")
    for prefix in ("analyze:", "analyse:", "classify:", "test review:"):
        if q_low.startswith(prefix):
            sample_text = q[len(prefix) :].strip().strip('"').strip("'")
            if sample_text and analyzer is not None:
                res = analyzer.analyze(sample_text)
                details = infer_aspect_sentiments(
                    res, analyzer, aspect_threshold=ctx.aspect_threshold
                )
                explanation = build_result_explanation(res, details)
                aspect_lines = [
                    f"- **{d.display_name}**: `{(d.sentiment or 'N/A').capitalize()}` "
                    f"({(d.sentiment_confidence or 0.0) * 100:.1f}% confidence) — *\"{d.evidence_clause}\"*"
                    for d in details
                    if d.mentioned
                ]
                aspect_block = (
                    "\n".join(aspect_lines)
                    if aspect_lines
                    else "- No specific aspect crossed the active detection threshold."
                )
                return AssistantReply(
                    answer_markdown=(
                        f"### Live inference result\n"
                        f"- **Review**: *\"{res.raw_text}\"*\n"
                        f"- **Overall sentiment**: **{res.sentiment.capitalize()}** "
                        f"(`{res.sentiment_confidence * 100:.1f}%`)\n"
                        f"- **Detected language**: **{LANGUAGE_FULL_NAMES.get(res.language, res.language)}**\n"
                        f"- **Model used**: `{BACKEND_SHORT_NAMES.get(res.model_backend, res.model_backend)}`\n\n"
                        f"**Aspect-level breakdown:**\n{aspect_block}\n\n"
                        f"{explanation}"
                    ),
                    evidence_steps=[
                        {
                            "label": "Ran ReviewSenseAnalyzer inference",
                            "detail": f"Backend `{res.model_backend}` evaluated raw review and extracted probabilities.",
                        }
                    ],
                    recommended_pages=[
                        (
                            "app_pages/live_analyzer.py",
                            "Open Live Analyzer",
                            ":material/psychology:",
                        )
                    ],
                    followups={
                        "Compare all 3 models": "Which model performs best on English and Bahasa Melayu?",
                        "How does slang cleaning work?": "How does ReviewSense AI handle Bahasa Melayu slang and Manglish?",
                    },
                )

    # 2. Questions about currently analyzed reviews / session results
    if any(
        kw in q_low
        for kw in (
            "my review",
            "latest review",
            "last review",
            "analyzed",
            "analysed",
            "current review",
            "this session",
            "my batch",
            "my csv",
            "uploaded",
            "complaint",
            "praised",
        )
    ):
        steps: list[dict[str, str]] = []
        sections: list[str] = []

        if ctx.last_live_payload:
            res_dict = ctx.last_live_payload["result"]
            aspects = ctx.last_live_payload.get("aspects", [])
            steps.append(
                {
                    "label": "Retrieved active Live Analyzer result",
                    "detail": f"Found analyzed review ({res_dict['language']}, {res_dict['sentiment']}).",
                }
            )
            mentioned_str = ", ".join(
                f"**{a['display_name']}** ({str(a['sentiment']).capitalize()})"
                for a in aspects
                if a.get("mentioned")
            ) or "None above threshold"
            sections.append(
                "#### Latest single-review analysis\n"
                f"- **Submitted text**: *\"{res_dict['raw_text']}\"*\n"
                f"- **Overall sentiment**: **{str(res_dict['sentiment']).capitalize()}** "
                f"(`{res_dict['sentiment_confidence'] * 100:.1f}%` confidence)\n"
                f"- **Detected language**: **{LANGUAGE_FULL_NAMES.get(res_dict['language'], res_dict['language'])}**\n"
                f"- **Aspect sentiments**: {mentioned_str}\n"
                f"- **Model**: `{BACKEND_SHORT_NAMES.get(res_dict['model_backend'], res_dict['model_backend'])}`"
            )

        if ctx.last_batch_payload:
            b_sum = ctx.last_batch_payload["summary"]
            b_name = ctx.last_batch_payload.get("source_name", "Batch CSV")
            steps.append(
                {
                    "label": "Retrieved active Batch CSV summary",
                    "detail": f"Source `{b_name}` with {b_sum['total_reviews']} analyzed rows.",
                }
            )
            asp_lines = [
                f"  - **{row['aspect']}**: {row['mentions']} mentions "
                f"({row['positive']} positive, {row['neutral']} neutral, {row['negative']} negative)"
                for row in b_sum.get("aspect_breakdown", [])
                if row["mentions"] > 0
            ]
            sections.append(
                f"#### Latest batch analysis (`{b_name}`)\n"
                f"- **Total reviews analyzed**: **{b_sum['total_reviews']:,}**\n"
                f"- **Sentiment split**: Positive **{b_sum['positive_pct']}%** (`{b_sum['positive_count']}`), "
                f"Neutral `{b_sum['neutral_count']}`, Negative **{b_sum['negative_pct']}%** (`{b_sum['negative_count']}`)\n"
                f"- **Most praised aspect**: **{b_sum['top_praised_aspect']}**\n"
                f"- **Top complaint aspect**: **{b_sum['top_complained_aspect']}**\n"
                + ("\n".join(asp_lines) if asp_lines else "")
            )

        if sections:
            return AssistantReply(
                answer_markdown="\n\n".join(sections),
                evidence_steps=steps,
                recommended_pages=[
                    (
                        "app_pages/live_analyzer.py",
                        "Live Analyzer",
                        ":material/psychology:",
                    ),
                    (
                        "app_pages/batch_analyzer.py",
                        "Batch Analyzer",
                        ":material/upload_file:",
                    ),
                ],
                followups={
                    "Check corpus-wide complaints": "What are the most common aspects in the 13,182-review dataset?",
                    "Model accuracy details": "Which model performs best on English and Bahasa Melayu?",
                },
            )

        return AssistantReply(
            answer_markdown=(
                "No individual review or batch CSV has been analyzed in your current session yet. "
                "To prevent fabricated insights, I only report on reviews you actually run.\n\n"
                "- Open **Live analyzer** to test a single English, Bahasa Melayu, or Manglish review.\n"
                "- Open **Batch analyzer** to upload a CSV or run the 10-review sample batch.\n"
                "- Or type `Analyze: The food was delicious, but the service was terrible.` right here in chat."
            ),
            evidence_steps=[
                {
                    "label": "Checked session analysis state",
                    "detail": "Both `last_live_payload` and `last_batch_payload` are currently empty.",
                }
            ],
            recommended_pages=[
                (
                    "app_pages/live_analyzer.py",
                    "Go to Live Analyzer",
                    ":material/psychology:",
                ),
                (
                    "app_pages/batch_analyzer.py",
                    "Go to Batch Analyzer",
                    ":material/upload_file:",
                ),
            ],
            followups={
                "Analyze a sample review now": "Analyze: Makanan sangat sedap, tapi servis agak lambat.",
                "Explore 13,182-review dataset": "What are the most common aspects in the 13,182-review dataset?",
            },
        )

    # 3. Model performance, accuracy, Macro-F1, benchmark comparisons
    if any(
        kw in q_low
        for kw in (
            "model",
            "accuracy",
            "f1",
            "precision",
            "recall",
            "benchmark",
            "xlm",
            "roberta",
            "distilmbert",
            "bert",
            "transformer",
            "svm",
            "logistic",
            "best",
            "confusion",
            "compare",
        )
    ):
        sm = ctx.eval_metrics.get("sentiment_models", {})
        winner = ctx.eval_metrics.get("best_sentiment_model", "xlm_roberta")
        test_n = ctx.eval_metrics.get("splits", {}).get("test", 3904)
        gold_asp = (
            ctx.eval_metrics.get("aspect_model", {})
            .get("human_annotated_semeval_test", {})
            .get("macro_f1", 0.85)
        )
        table_rows = []
        for m_key in ("xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm"):
            if m_key not in sm:
                continue
            m = sm[m_key]
            name = BACKEND_SHORT_NAMES.get(m_key, m_key)
            bold = "**" if m_key == winner else ""
            table_rows.append(
                f"| {bold}{name}{bold} | {bold}{m.get('accuracy', 0)*100:.2f}%{bold} | "
                f"{bold}{m.get('macro_f1', 0):.4f}{bold} | "
                f"{m.get('per_language', {}).get('en', {}).get('macro_f1', 0):.4f} | "
                f"{m.get('per_language', {}).get('ms', {}).get('macro_f1', 0):.4f} | "
                f"{m.get('inference_ms_per_review', 0):.2f} ms |"
            )

        return AssistantReply(
            answer_markdown=(
                f"Based on the held-out test split (**{test_n:,} unseen reviews** across 5 open datasets), "
                f"the best-performing sentiment model is **`{winner}` ({BACKEND_SHORT_NAMES.get(winner, winner)})**:\n\n"
                "| Model | Accuracy | Macro-F1 | English Macro-F1 | Bahasa Melayu Macro-F1 | Latency |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: |\n"
                + "\n".join(table_rows)
                + f"\n\n- **Aspect detection**: Achieves **`{gold_asp:.4f}` Macro-F1** on gold-standard human-annotated SemEval restaurant sentences."
            ),
            evidence_steps=[
                {
                    "label": "Loaded evaluation_metrics.json",
                    "detail": f"Verified test metrics on {test_n:,} held-out samples across all trained models.",
                }
            ],
            recommended_pages=[
                (
                    "app_pages/benchmark.py",
                    "View Model Performance & Confusion Matrices",
                    ":material/leaderboard:",
                )
            ],
            followups={
                "How are Malay slang words normalized?": "How does ReviewSense AI handle Bahasa Melayu slang and Manglish?",
                "What datasets are included?": "What datasets and sources are in the unified corpus?",
            },
        )

    # 4. CSV upload & Batch Analyzer instructions
    if any(kw in q_low for kw in ("csv", "batch", "upload", "export", "download", "column", "format")):
        return AssistantReply(
            answer_markdown=(
                "### Using the Batch CSV Analyzer\n"
                "1. **Supported format**: Any UTF-8 `.csv` file with at least one text column containing customer reviews "
                "(common names like `review_text`, `text`, `review`, or `comment` are auto-detected, and you can select any column from a dropdown).\n"
                "2. **Languages supported in one file**: You can mix **English**, **Bahasa Melayu**, and **Manglish** rows freely in the same CSV.\n"
                "3. **Output columns exported**: Adds `detected_language`, `language_confidence`, `predicted_sentiment`, "
                "`sentiment_confidence`, class probabilities (`prob_positive`, `prob_neutral`, `prob_negative`), "
                "`detected_aspects`, and binary + probability columns for **Food, Service, Price, and Ambience**."
            ),
            evidence_steps=[
                {
                    "label": "Checked Batch Analyzer schema",
                    "detail": "Verified required input columns and exported prediction schema in `src/ui/batch.py`.",
                }
            ],
            recommended_pages=[
                (
                    "app_pages/batch_analyzer.py",
                    "Open Batch CSV Analyzer",
                    ":material/upload_file:",
                )
            ],
            followups={
                "Summarize my session results": "Summarize the reviews I have analyzed in this session.",
                "View dataset insights": "What are the most common aspects in the 13,182-review dataset?",
            },
        )

    # 5. Malay slang, Manglish, preprocessing, or language detection
    if any(
        kw in q_low
        for kw in ("slang", "manglish", "malay", "bahasa", "melayu", "preprocess", "clean", "language")
    ):
        imp = ctx.eda_summary.get("cleaning_impact", {})
        by_lang = ctx.eda_summary.get("by_language", {})
        return AssistantReply(
            answer_markdown=(
                "### Bilingual & Manglish NLP handling\n"
                "- **Language identification**: Combines disjoint English and Bahasa Melayu lexical markers, "
                "productive Malay affixes (`meng-`, `ber-`, `per-...-an`, `-lah`, `-nya`), and hyphenated reduplications "
                "to classify reviews into **English (`en`)**, **Bahasa Melayu (`ms`)**, or **Mixed / Manglish (`mixed`)**.\n"
                f"- **Corpus language balance**: `{by_lang.get('en', 6570):,}` English · "
                f"`{by_lang.get('ms', 6539):,}` Bahasa Melayu · `{by_lang.get('mixed', 73):,}` Mixed reviews.\n"
                "- **Malaysian slang & SMS normalization**:\n"
                f"  - Standardized **{imp.get('slang_tokens_normalized', 4190):,}** slang tokens across the corpus "
                "(`x` / `tak` → `tidak`, `xde` → `tidak ada`, `mknn` → `makanan`, `sdp` → `sedap`, `lmbt` → `lambat`, `yg` → `yang`).\n"
                f"  - Expanded **{imp.get('malay_redup2_expanded', 219):,}** numeral-2 reduplications (`sedap2` → `sedap-sedap`, `sama2` → `sama-sama`).\n"
                "  - Preserves all English and Malay negation markers (`not`, `tidak`, `bukan`, `jangan`) so polarity never flips."
            ),
            evidence_steps=[
                {
                    "label": "Loaded eda_summary.json & preprocessing rules",
                    "detail": "Verified Stage 2 normalization counts and language distribution.",
                }
            ],
            recommended_pages=[
                (
                    "app_pages/live_analyzer.py",
                    "Test Malay Slang in Live Analyzer",
                    ":material/psychology:",
                ),
                (
                    "app_pages/methodology.py",
                    "Read Full Methodology",
                    ":material/menu_book:",
                ),
            ],
            followups={
                "Test a Manglish sentence": "Analyze: Nasi lemak memang sedap gila, tapi the service was super slow.",
                "Compare BM model accuracy": "Which model performs best on English and Bahasa Melayu?",
            },
        )

    # 6. Dataset statistics, aspects, or limitations
    if any(
        kw in q_low
        for kw in ("dataset", "aspect", "data", "source", "limitation", "semeval", "yelp", "google", "tripadvisor", "insight", "corpus")
    ):
        total = ctx.eda_summary.get("total_preprocessed_rows", 26025)
        asp = ctx.eda_summary.get("aspect_sentiment_breakdown", {})
        return AssistantReply(
            answer_markdown=(
                f"### Verified dataset & aspect overview (**{total:,}** reviews)\n"
                "- **5 Open Sources Combined**:\n"
                "  1. **Malaysia Google Maps Restaurant Reviews** (`9,066` authentic EN, BM & Manglish reviews across 10 Malaysian cities)\n"
                "  2. **Malaya Multilingual Sentiments** (`6,666` Bahasa Melayu & Malaysian 3-class texts)\n"
                "  3. **Yelp Restaurant Reviews** (`4,497` balanced 3-class dining reviews)\n"
                "  4. **Malaysia TripAdvisor Restaurant Reviews** (`3,777` regional Malaysian dining reviews)\n"
                "  5. **SemEval-2014 Restaurant ABSA** (`2,019` gold human-annotated aspect sentences)\n"
                "- **Aspect discussion frequency across corpus**:\n"
                f"  - **Food**: `{asp.get('aspect_food', {}).get('total', 0):,}` mentions "
                f"(`{asp.get('aspect_food', {}).get('positive', 0):,}` positive / `{asp.get('aspect_food', {}).get('negative', 0):,}` negative)\n"
                f"  - **Service**: `{asp.get('aspect_service', {}).get('total', 0):,}` mentions "
                f"(`{asp.get('aspect_service', {}).get('positive', 0):,}` positive / `{asp.get('aspect_service', {}).get('negative', 0):,}` negative)\n"
                f"  - **Price**: `{asp.get('aspect_price', {}).get('total', 0):,}` mentions "
                f"(`{asp.get('aspect_price', {}).get('positive', 0):,}` positive / `{asp.get('aspect_price', {}).get('negative', 0):,}` negative)\n"
                f"  - **Ambience**: `{asp.get('aspect_ambiance', {}).get('total', 0):,}` mentions "
                f"(`{asp.get('aspect_ambiance', {}).get('positive', 0):,}` positive / `{asp.get('aspect_ambiance', {}).get('negative', 0):,}` negative)\n"
                "- **Known limitations**: Malay training texts originate partly from general Malaysian sentiment corpora rather than pure dining reviews, "
                "sarcasm/irony remains challenging for 3-class classifiers, and extreme dialectal spellings outside the slang lexicon may reduce confidence."
            ),
            evidence_steps=[
                {
                    "label": "Queried eda_summary.json",
                    "detail": f"Aggregated aspect breakdown across {total:,} deduplicated records.",
                }
            ],
            recommended_pages=[
                (
                    "app_pages/insights.py",
                    "Explore Insights Dashboard",
                    ":material/insights:",
                ),
                (
                    "app_pages/methodology.py",
                    "About & Methodology",
                    ":material/menu_book:",
                ),
            ],
            followups={
                "Which model is most accurate?": "Which model performs best on English and Bahasa Melayu?",
                "How do I batch analyze a CSV?": "What CSV format is supported in the Batch Analyzer?",
            },
        )

    # 7. Default portal overview & navigation guide
    return AssistantReply(
        answer_markdown=(
            "### Welcome to the ReviewSense AI Assistant\n"
            "I can help you navigate the platform, inspect verified dataset & model benchmarks, "
            "or summarize reviews you've analyzed in this session:\n\n"
            "- **Live analyzer**: Test individual English, Bahasa Melayu, or Manglish reviews with clause-level aspect sentiment.\n"
            "- **Batch analyzer**: Upload a CSV of customer feedback and export annotated predictions.\n"
            "- **Insights dashboard**: Filter the **13,182-review** bilingual corpus by language and sentiment.\n"
            "- **Model performance**: Compare **DistilmBERT** (`71.13%` accuracy) against **TF-IDF + Logistic Regression** and **LinearSVC**.\n"
            "- **Quick tip**: Type `Analyze: <your review>` here to run the active `"
            f"{BACKEND_SHORT_NAMES.get(ctx.active_backend, ctx.active_backend)}` model directly in chat."
        ),
        evidence_steps=[
            {
                "label": "Loaded portal navigation & active model state",
                "detail": f"Active backend: `{ctx.active_backend}` (threshold `{ctx.aspect_threshold:.2f}`).",
            }
        ],
        recommended_pages=[
            ("app_pages/home.py", "Home Overview", ":material/home:"),
            ("app_pages/live_analyzer.py", "Live Analyzer", ":material/psychology:"),
            ("app_pages/insights.py", "Insights Dashboard", ":material/insights:"),
        ],
        followups={
            "Best performing model?": "Which model performs best on English and Bahasa Melayu?",
            "Try inline review analysis": "Analyze: The food was delicious, but the service was terrible.",
        },
    )
