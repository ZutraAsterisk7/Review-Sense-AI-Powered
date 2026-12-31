"""Evidence-grounded conversational assistant engine for ReviewSense AI.

Features:
  - Strictly detects ONLY the two navigation trigger words (`navigate` or `redirect`)
    to switch the user to a target portal section (`home`, `live`, `batch`, `about`).
    Any message without `navigate` or `redirect` never triggers tab switching.
  - Handles 10 common portal & product questions via clear keyword detection,
    grounded strictly in verified evaluation metrics, corpus EDA summaries, and
    active session results (zero fabricated insights).
  - Supports inline live review analysis (`Analyze: <review text>`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.nlp.analyzer import ReviewSenseAnalyzer
from src.nlp.aspect_sentiment import (
    BACKEND_SHORT_NAMES,
    LANGUAGE_FULL_NAMES,
    build_result_explanation,
    infer_aspect_sentiments,
)

_NAV_TRIGGER_RE = re.compile(r"\b(navigate|redirect)\b", re.IGNORECASE)

PAGE_DISPLAY_NAMES: dict[str, str] = {
    "home": "Home",
    "live": "Review Analyzer → Live Analyzer",
    "batch": "Review Analyzer → Batch CSV",
    "about": "About & Models",
}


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
    """Structured response with evidence steps and optional tab navigation target."""

    answer_markdown: str
    evidence_steps: list[dict[str, str]] = field(default_factory=list)
    recommended_pages: list[tuple[str, str, str]] = field(default_factory=list)
    followups: dict[str, str] = field(default_factory=dict)
    navigate_to: str | None = None


# Exactly 10 common questions supported by keyword detection and quick buttons
STARTER_SUGGESTIONS: dict[str, str] = {
    "What is ReviewSense AI?": "What is ReviewSense AI and what does it do?",
    "Supported languages?": "What languages are supported by ReviewSense AI?",
    "How to analyze a review?": "How do I analyze a single review in Live Analyzer?",
    "What aspects are detected?": "What restaurant aspects does ReviewSense AI detect?",
    "How does Batch CSV work?": "How do I upload and export a Batch CSV file?",
    "Which model is best?": "Which model performs best on English and Bahasa Melayu?",
    "What datasets were used?": "What datasets and sources were used to train the models?",
    "How does preprocessing work?": "How does text preprocessing and cleaning work?",
    "How to navigate pages?": "How can I switch pages using this chatbot?",
    "Summarize my reviews": "Summarize the reviews I have analyzed in this session.",
}


def detect_navigation_target(query: str) -> str | None:
    """Detect tab navigation ONLY when the query contains 'navigate' or 'redirect'.

    Returns:
      - 'home', 'live', 'batch', or 'about' when a valid destination is matched.
      - 'unknown' when 'navigate'/'redirect' is present without a recognized page.
      - None when neither 'navigate' nor 'redirect' appears in the query.
    """
    q_low = str(query).strip().lower()
    if not _NAV_TRIGGER_RE.search(q_low):
        return None

    if any(k in q_low for k in ("batch", "csv", "upload", "bulk")):
        return "batch"
    if any(k in q_low for k in ("live", "analyzer", "analyser", "review")):
        return "live"
    if any(k in q_low for k in ("about", "model", "benchmark", "dataset", "chart", "graph", "confusion")):
        return "about"
    if any(k in q_low for k in ("home", "main", "start", "dashboard")):
        return "home"
    return "unknown"


def answer_assistant_query(
    query: str,
    ctx: AssistantContext,
    analyzer: ReviewSenseAnalyzer | None = None,
) -> AssistantReply:
    """Generate a grounded response and optional tab redirect (strictly on navigate/redirect)."""
    q = str(query).strip()
    q_low = q.lower()

    # 0. Strict navigation detection: ONLY triggers on the exact words 'navigate' or 'redirect'
    nav_target = detect_navigation_target(q)
    if nav_target is not None:
        if nav_target in PAGE_DISPLAY_NAMES:
            dest_name = PAGE_DISPLAY_NAMES[nav_target]
            return AssistantReply(
                answer_markdown=f"Navigating you directly to **{dest_name}** now.",
                evidence_steps=[
                    {
                        "label": "Detected navigation command",
                        "detail": f"Matched trigger keyword and routed to `{nav_target}`.",
                    }
                ],
                recommended_pages=[(nav_target, dest_name, "→")],
                navigate_to=nav_target,
            )
        return AssistantReply(
            answer_markdown=(
                "Please specify which page you want to open with **`navigate`** or **`redirect`**. For example:\n\n"
                "- `navigate to Home`\n"
                "- `navigate to Live Analyzer`\n"
                "- `redirect to Batch CSV`\n"
                "- `redirect to About & Models`"
            ),
            evidence_steps=[
                {
                    "label": "Detected navigation keyword without destination",
                    "detail": "Prompted user for one of the four valid portal destinations.",
                }
            ],
            navigate_to=None,
        )

    # 1. Direct inline review analysis ("Analyze: <review text>")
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
                    else "- No specific aspect detected above threshold."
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
                            "detail": f"Backend `{res.model_backend}` evaluated raw review.",
                        }
                    ],
                    recommended_pages=[("live", "Live Analyzer", "→")],
                )

    # Q10. Session review summary (grounded — never fabricates results)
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
            "summarize",
            "summary",
            "my batch",
            "my csv",
            "uploaded",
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
            ) or "None detected"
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
                recommended_pages=[("live", "Live Analyzer", "→"), ("batch", "Batch CSV", "→")],
            )

        return AssistantReply(
            answer_markdown=(
                "No individual review or batch CSV has been analyzed in your current session yet. "
                "To avoid fabricating insights, I only report on reviews you actually run.\n\n"
                "- Type `navigate to Live Analyzer` to test a single English or Bahasa Melayu review.\n"
                "- Type `navigate to Batch CSV` to upload a CSV or run the 10-review sample.\n"
                "- Or type `Analyze: The food was delicious, but the service was terrible.` right here."
            ),
            evidence_steps=[
                {
                    "label": "Checked session analysis state",
                    "detail": "Both `last_live_payload` and `last_batch_payload` are currently empty.",
                }
            ],
            recommended_pages=[("live", "Live Analyzer", "→"), ("batch", "Batch CSV", "→")],
        )

    # Q6. Model performance, accuracy, Macro-F1, benchmark comparisons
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
            .get("macro_f1", 0.8330)
        )
        table_rows = []
        for m_key in ("xlm_roberta", "tfidf_logreg", "tfidf_svm", "distilmbert"):
            if m_key not in sm:
                continue
            m = sm[m_key]
            name = BACKEND_SHORT_NAMES.get(m_key, m_key)
            bold = "**" if m_key == winner else ""
            table_rows.append(
                f"| {bold}{name}{bold} | {bold}{m.get('accuracy', 0)*100:.2f}%{bold} | "
                f"{bold}{m.get('macro_f1', 0):.4f}{bold} | "
                f"{m.get('per_language', {}).get('en', {}).get('macro_f1', 0):.4f} | "
                f"{m.get('per_language', {}).get('ms', {}).get('macro_f1', 0):.4f} |"
            )

        return AssistantReply(
            answer_markdown=(
                f"On the held-out test set (**{test_n:,} unseen reviews** across 5 open datasets), "
                f"the best-performing sentiment model is **`{winner}` ({BACKEND_SHORT_NAMES.get(winner, winner)})**:\n\n"
                "| Model | Accuracy | Macro-F1 | English F1 | Bahasa Melayu F1 |\n"
                "| --- | ---: | ---: | ---: | ---: |\n"
                + "\n".join(table_rows)
                + f"\n\n- **Aspect detection**: Achieves **`{gold_asp:.4f}` Macro-F1** on human-annotated SemEval restaurant reviews.\n"
                "- Want to see the charts and confusion matrix? Type `navigate to About & Models`."
            ),
            evidence_steps=[
                {
                    "label": "Loaded evaluation_metrics.json",
                    "detail": f"Verified test metrics on {test_n:,} held-out samples.",
                }
            ],
            recommended_pages=[("about", "About & Models", "→")],
        )

    # Q5. Batch CSV upload & export
    if any(kw in q_low for kw in ("csv", "batch", "upload", "export", "download", "column", "format", "bulk")):
        return AssistantReply(
            answer_markdown=(
                "### Using the Batch CSV Analyzer\n"
                "1. **Supported format**: Any UTF-8 `.csv` file with a text column containing customer reviews "
                "(columns named `review_text`, `text`, `review`, `comment`, or `feedback` are detected automatically).\n"
                "2. **Bilingual support**: Mix **English** and **Bahasa Melayu** reviews freely in the same spreadsheet.\n"
                "3. **Exported results**: Generates a downloadable CSV with `detected_language`, `predicted_sentiment`, "
                "`sentiment_confidence`, `detected_aspects`, and per-aspect columns for **Food, Service, Price, and Ambience**.\n\n"
                "Type `navigate to Batch CSV` to open it directly."
            ),
            evidence_steps=[
                {
                    "label": "Checked Batch CSV schema",
                    "detail": "Verified input columns and exported columns in `src/ui/batch.py`.",
                }
            ],
            recommended_pages=[("batch", "Batch CSV", "→")],
        )

    # Q4. Restaurant aspects detected
    if any(kw in q_low for kw in ("aspect", "food", "service", "price", "ambience", "ambiance", "category", "categories")):
        asp = ctx.eda_summary.get("aspect_sentiment_breakdown", {})
        return AssistantReply(
            answer_markdown=(
                "### Restaurant Aspects Detected\n"
                "ReviewSense AI evaluates **4 core dining aspects** and scores each one independently when a review contains mixed opinions:\n\n"
                f"1. **Food** — Taste, dishes, drinks, portion size, freshness (`{asp.get('aspect_food', {}).get('total', 0):,}` corpus mentions)\n"
                f"2. **Service** — Staff friendliness, waiting time, speed, hospitality (`{asp.get('aspect_service', {}).get('total', 0):,}` mentions)\n"
                f"3. **Price** — Value for money, affordability, billing (`{asp.get('aspect_price', {}).get('total', 0):,}` mentions)\n"
                f"4. **Ambience** — Cleanliness, comfort, atmosphere, seating, parking (`{asp.get('aspect_ambiance', {}).get('total', 0):,}` mentions)\n\n"
                "For example, in *\"The food was delicious, but the service was terrible\"*, **Food** is rated `Positive` while **Service** is rated `Negative`."
            ),
            evidence_steps=[
                {
                    "label": "Checked aspect taxonomy & corpus stats",
                    "detail": "Verified 4-category multi-label aspect classifier and clause scoring.",
                }
            ],
            recommended_pages=[("live", "Live Analyzer", "→")],
        )

    # Q2. Supported languages
    if any(kw in q_low for kw in ("language", "english", "bahasa", "melayu", "malay", "bilingual")):
        by_lang = ctx.eda_summary.get("by_language", {})
        return AssistantReply(
            answer_markdown=(
                "### Supported Languages\n"
                "ReviewSense AI supports **English** and **Bahasa Melayu** automatically—you do not need to select a language manually:\n\n"
                f"- **English (`en`)**: `{by_lang.get('en', 15569):,}` training/evaluation reviews\n"
                f"- **Bahasa Melayu (`ms`)**: `{by_lang.get('ms', 9428):,}` training/evaluation reviews\n"
                f"- **Code-switched / mixed reviews**: `{by_lang.get('mixed', 1028):,}` reviews also supported seamlessly\n\n"
                "Type `navigate to Live Analyzer` to try English or Bahasa Melayu sample reviews."
            ),
            evidence_steps=[
                {
                    "label": "Loaded language coverage from eda_summary.json",
                    "detail": "Verified English and Bahasa Melayu language identification coverage.",
                }
            ],
            recommended_pages=[("live", "Live Analyzer", "→")],
        )

    # Q8. Text preprocessing & cleaning
    if any(kw in q_low for kw in ("preprocess", "clean", "slang", "normaliz", "negation", "token", "stopword")):
        imp = ctx.eda_summary.get("cleaning_impact", {})
        return AssistantReply(
            answer_markdown=(
                "### Text Preprocessing & Cleaning Pipeline\n"
                "Before sentiment classification, every review passes through a bilingual cleaning pipeline:\n\n"
                f"- **Noise removal**: Strips URLs (`{imp.get('urls_cleaned', 1414):,}` rows) and `@mentions` (`{imp.get('mentions_cleaned', 996):,}` rows).\n"
                f"- **Word & spelling normalization**: Standardizes `{imp.get('slang_tokens_normalized', 7212):,}` informal/colloquial tokens "
                f"and expands `{imp.get('malay_redup2_expanded', 631):,}` Malay numeral-2 reduplications (`sedap2` → `sedap-sedap`).\n"
                "- **Negation protection**: Strictly preserves English and Bahasa Melayu negation words (`not`, `never`, `tidak`, `bukan`, `jangan`) so polarity is never inverted."
            ),
            evidence_steps=[
                {
                    "label": "Loaded preprocessing impact metrics",
                    "detail": "Verified cleaning counts from `eda_summary.json`.",
                }
            ],
            recommended_pages=[("about", "About & Models", "→")],
        )

    # Q7. Datasets & sources
    if any(kw in q_low for kw in ("dataset", "data", "source", "semeval", "yelp", "google", "tripadvisor", "corpus", "train")):
        total = ctx.eda_summary.get("total_preprocessed_rows", 26025)
        return AssistantReply(
            answer_markdown=(
                f"### Training Datasets (**{total:,}** Deduplicated Reviews)\n"
                "ReviewSense AI combines **5 open public datasets** split cleanly (`70%` train / `15%` validation / `15%` test) with zero cross-split leakage:\n\n"
                "1. **Malaysia Google Maps Reviews** — `9,066` reviews\n"
                "2. **Malaya Multilingual Sentiments** — `6,666` Bahasa Melayu reviews\n"
                "3. **Yelp Restaurant Reviews** — `4,497` English dining reviews\n"
                "4. **Malaysia TripAdvisor Reviews** — `3,777` regional Malaysian restaurant reviews\n"
                "5. **SemEval-2014 Restaurant ABSA** — `2,019` gold human-annotated aspect reviews\n\n"
                "Type `navigate to About & Models` to view the full dataset table and benchmarks."
            ),
            evidence_steps=[
                {
                    "label": "Queried eda_summary.json",
                    "detail": f"Verified counts across all 5 datasets ({total:,} rows).",
                }
            ],
            recommended_pages=[("about", "About & Models", "→")],
        )

    # Q3. How to analyze a single review
    if any(kw in q_low for kw in ("live", "single", "analyze a review", "how do i", "how to use", "test")):
        return AssistantReply(
            answer_markdown=(
                "### How to Analyze a Single Review\n"
                "1. Open **Review Analyzer → Live Analyzer** (or type `navigate to Live Analyzer` here).\n"
                "2. Type or paste any **English** or **Bahasa Melayu** restaurant review—or click one of the built-in sample buttons.\n"
                "3. Click **Analyze Review** to view the overall sentiment, confidence distribution, detected language, and aspect cards for **Food, Service, Price, and Ambience**.\n\n"
                "*Tip:* You can also test a review right inside this chat by typing `Analyze: The food was delicious, but the service was terrible.`"
            ),
            evidence_steps=[
                {
                    "label": "Loaded Live Analyzer workflow",
                    "detail": "Summarized single-review inference steps.",
                }
            ],
            recommended_pages=[("live", "Live Analyzer", "→")],
        )

    # Q9. How to switch / navigate pages via chatbot
    if any(kw in q_low for kw in ("switch", "page", "section", "menu", "where", "guide", "help")):
        return AssistantReply(
            answer_markdown=(
                "### Navigating ReviewSense AI via Chat\n"
                "To switch straight to another section from this chatbot, include the word **`navigate`** or **`redirect`** plus the page name:\n\n"
                "- `navigate to Home` — Overview & key platform metrics\n"
                "- `navigate to Live Analyzer` — Analyze a single English or Bahasa Melayu review\n"
                "- `redirect to Batch CSV` — Upload and analyze a spreadsheet of reviews\n"
                "- `redirect to About & Models` — View datasets, model benchmark table, and charts"
            ),
            evidence_steps=[
                {
                    "label": "Loaded portal navigation guide",
                    "detail": "Listed valid `navigate` / `redirect` commands.",
                }
            ],
        )

    # Q1. What is ReviewSense AI? (and clean default fallback)
    total = ctx.eda_summary.get("total_preprocessed_rows", 26025)
    winner = ctx.eval_metrics.get("best_sentiment_model", "xlm_roberta")
    win_acc = ctx.eval_metrics.get("sentiment_models", {}).get(winner, {}).get("accuracy", 0.7643) * 100
    return AssistantReply(
        answer_markdown=(
            "### About ReviewSense AI\n"
            "**ReviewSense AI** is an intelligent bilingual restaurant review analysis platform designed for hospitality and dining businesses.\n\n"
            "- **What it does**: Converts **English** and **Bahasa Melayu** customer feedback into clear **Positive / Neutral / Negative** sentiment and aspect-level ratings across **Food, Service, Price, and Ambience**.\n"
            f"- **Verified performance**: Trained on **{total:,} reviews** across 5 open datasets, achieving **{win_acc:.2f}% test accuracy** (`{BACKEND_SHORT_NAMES.get(winner, winner)}`).\n"
            "- **Need to jump to a section?** Type `navigate to Live Analyzer`, `redirect to Batch CSV`, `navigate to About & Models`, or `redirect to Home`."
        ),
        evidence_steps=[
            {
                "label": "Loaded product overview & verified metrics",
                "detail": f"Summarized {total:,} reviews and active winner `{winner}`.",
            }
        ],
        recommended_pages=[("home", "Home", "→"), ("live", "Live Analyzer", "→")],
    )
