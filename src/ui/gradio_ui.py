"""Streamlined dark-themed Gradio SaaS portal for ReviewSense AI.

Built strictly around the BAXI 3413 Natural Language Processing group project scope:
  1. Home           — Project overview, verified stats, and quick navigation.
  2. Review Analyzer — Two clean tabs:
                       * Live Analyzer (single EN / BM / Manglish review + 4 aspects)
                       * Batch CSV (upload CSV, inspect table, download results)
  3. AI Assistant   — Evidence-grounded chatbot answering 9+ common project/portal
                       queries with working tab-redirect buttons.
  4. About & Models — System overview, NLP techniques aligned with syllabus,
                       5-dataset provenance, 4-model comparison, winning confusion
                       matrix, and strengths/limitations.
"""

from __future__ import annotations

import html
import json
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.settings import (
    ASPECT_CATEGORIES,
    EDA_SUMMARY_PATH,
    MODEL_METRICS_PATH,
)
from src.nlp import ReviewSenseAnalyzer, get_default_best_backend
from src.nlp.aspect_sentiment import (
    ASPECT_DISPLAY_NAMES,
    AspectSentimentDetail,
    BACKEND_SHORT_NAMES,
    LANGUAGE_FULL_NAMES,
    build_result_explanation,
    infer_aspect_sentiments,
)
from src.nlp.assistant_engine import (
    STARTER_SUGGESTIONS,
    AssistantContext,
    answer_assistant_query,
)
from src.ui.batch import (
    analyze_dataframe_reviews,
    build_sample_demo_dataframe,
    summarize_batch_results,
)

FIXED_ASPECT_THRESHOLD: float = 0.50

QUICK_SAMPLES: list[tuple[str, str]] = [
    ("English (Contrastive)", "The food was delicious, but the service was terrible."),
    (
        "Bahasa Melayu (Contrastive)",
        "Makanan dekat restoran ni sangat sedap dan harga berbaloi, tapi servis pekerja terlalu lambat.",
    ),
    (
        "Malay SMS Slang",
        "Mknn kt kdai ni x sdp langsung!! Meja kotor, hrga mhl gila & svs sgt lmbt...",
    ),
    (
        "Malaysian Manglish",
        "Nasi lemak and teh tarik memang sedap2 belaka, cozy place, tapi the service was super slow during lunch.",
    ),
    (
        "Gen-Z Malay Slang",
        "aku rasa mknan ni bishe je tapi service dorg padu",
    ),
]

SENTIMENT_COLORS: dict[str, tuple[str, str, str]] = {
    "positive": ("#10B981", "rgba(16, 185, 129, 0.14)", "rgba(16, 185, 129, 0.40)"),
    "neutral": ("#F59E0B", "rgba(245, 158, 11, 0.14)", "rgba(245, 158, 11, 0.40)"),
    "negative": ("#EF4444", "rgba(239, 68, 68, 0.14)", "rgba(239, 68, 68, 0.40)"),
}

CUSTOM_CSS = """
:root {
    --rs-bg: #0B0F19;
    --rs-surface: #121826;
    --rs-surface-2: #161E31;
    --rs-border: #1F2937;
    --rs-text: #F1F5F9;
    --rs-muted: #94A3B8;
    --rs-primary: #5B5BD6;
    --rs-blue: #3B82F6;
    --rs-violet: #8B5CF6;
}

body, .gradio-container {
    background-color: var(--rs-bg) !important;
    color: var(--rs-text) !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 16px 24px 40px 24px !important;
}

/* Brand topbar */
.rs-brand {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 4px 14px 4px;
    border-bottom: 1px solid var(--rs-border);
    margin-bottom: 14px;
}
.rs-brand-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.rs-brand-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
}
.rs-brand-sub {
    font-size: 0.82rem;
    color: var(--rs-muted);
}

/* Tabs polish */
.tabs > .tab-nav {
    border-bottom: 1px solid var(--rs-border) !important;
    gap: 6px;
}
.tabs > .tab-nav button {
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    color: var(--rs-muted) !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 10px 18px !important;
    border: none !important;
}
.tabs > .tab-nav button.selected {
    color: #F8FAFC !important;
    background: rgba(91, 91, 214, 0.14) !important;
    border-bottom: 2px solid var(--rs-blue) !important;
}

/* Cards */
.rs-card {
    background: var(--rs-surface);
    border: 1px solid var(--rs-border);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 14px;
}
.rs-hero {
    background: linear-gradient(135deg, #111827 0%, #141B34 100%);
    border: 1px solid #263149;
    border-radius: 16px;
    padding: 34px 32px;
    margin-bottom: 16px;
}
.rs-hero h1 {
    font-size: 2.15rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 12px 0 10px 0;
    letter-spacing: -0.03em;
}
.rs-hero p {
    font-size: 1.02rem;
    line-height: 1.6;
    color: #CBD5E1;
    max-width: 760px;
    margin: 0;
}

.rs-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}
.rs-pill {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 999px;
    letter-spacing: 0.01em;
}
.rs-pill-violet { color: #C4B5FD; background: rgba(139, 92, 246, 0.14); border: 1px solid rgba(139, 92, 246, 0.35); }
.rs-pill-blue   { color: #93C5FD; background: rgba(59, 130, 246, 0.14);  border: 1px solid rgba(59, 130, 246, 0.35); }
.rs-pill-green  { color: #6EE7B7; background: rgba(16, 185, 129, 0.14);  border: 1px solid rgba(16, 185, 129, 0.35); }
.rs-pill-slate  { color: #CBD5E1; background: rgba(148, 163, 184, 0.12); border: 1px solid rgba(148, 163, 184, 0.25); }

/* Stats grid */
.rs-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 10px 0 14px 0;
}
.rs-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 12px;
}
@media (max-width: 820px) {
    .rs-grid-3, .rs-grid-4 { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 520px) {
    .rs-grid-3, .rs-grid-4 { grid-template-columns: 1fr; }
}

.rs-stat {
    background: var(--rs-surface);
    border: 1px solid var(--rs-border);
    border-radius: 12px;
    padding: 18px 20px;
}
.rs-stat-label { font-size: 0.80rem; color: var(--rs-muted); font-weight: 500; margin-bottom: 6px; }
.rs-stat-value { font-size: 1.75rem; font-weight: 700; color: #F8FAFC; line-height: 1.15; }
.rs-stat-sub   { font-size: 0.78rem; color: #64748B; margin-top: 6px; }

/* Aspect cards */
.rs-aspect {
    background: var(--rs-surface-2);
    border: 1px solid var(--rs-border);
    border-radius: 12px;
    padding: 14px 16px;
}
.rs-aspect-title {
    font-size: 0.90rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 8px;
}
.rs-aspect-quote {
    font-size: 0.78rem;
    color: #94A3B8;
    font-style: italic;
    margin-top: 8px;
    line-height: 1.4;
}

/* Probability bars */
.rs-bar-row {
    display: grid;
    grid-template-columns: 82px 1fr 56px;
    align-items: center;
    gap: 10px;
    margin: 9px 0;
    font-size: 0.86rem;
}
.rs-bar-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: #1F2937;
    overflow: hidden;
}
.rs-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.rs-section-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #E2E8F0;
    margin: 16px 0 8px 0;
}

.rs-explain {
    background: rgba(59, 130, 246, 0.08);
    border-left: 3px solid #3B82F6;
    border-radius: 0 8px 8px 0;
    padding: 12px 15px;
    color: #CBD5E1;
    font-size: 0.90rem;
    line-height: 1.55;
    margin-top: 14px;
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, #5B5BD6 0%, #3B82F6 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
"""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_analyzer() -> ReviewSenseAnalyzer:
    """Load and cache the single best available sentiment model automatically."""
    return ReviewSenseAnalyzer(
        backend=get_default_best_backend(),
        aspect_threshold=FIXED_ASPECT_THRESHOLD,
    )


def _format_sentiment_pill(sentiment: str, text: str | None = None) -> str:
    color, bg, border = SENTIMENT_COLORS.get(
        sentiment.lower(), ("#94A3B8", "rgba(148,163,184,0.12)", "rgba(148,163,184,0.3)")
    )
    label = html.escape(text or sentiment.capitalize())
    return (
        f'<span class="rs-pill" style="color:{color};background:{bg};'
        f'border:1px solid {border};">{label}</span>'
    )


def _build_home_hero_html(eda: dict[str, Any], metrics: dict[str, Any]) -> str:
    total = int(eda.get("total_preprocessed_rows", 26025))
    by_lang = eda.get("by_language", {})
    slang = int(eda.get("cleaning_impact", {}).get("slang_tokens_normalized", 7212))
    winner = metrics.get("best_sentiment_model", "xlm_roberta")
    win_stats = metrics.get("sentiment_models", {}).get(winner, {})
    best_acc = win_stats.get("accuracy", 0.7643) * 100.0
    best_f1 = win_stats.get("macro_f1", 0.7486)

    return f"""
    <div class="rs-hero">
        <div class="rs-pill-row">
            <span class="rs-pill rs-pill-violet">Bilingual NLP Portal</span>
            <span class="rs-pill rs-pill-blue">English · Bahasa Melayu · Manglish</span>
            <span class="rs-pill rs-pill-green">BAXI 3413 Group Project</span>
        </div>
        <h1>ReviewSense AI</h1>
        <p>
            Intelligent restaurant review sentiment and aspect analysis system. Turn raw customer
            feedback in <strong>English</strong>, <strong>Bahasa Melayu</strong>, and <strong>Malaysian Manglish</strong>
            into clear overall polarity and aspect-level opinions for
            <strong>Food, Service, Price, and Ambience</strong>.
        </p>
    </div>
    <div class="rs-grid-3">
        <div class="rs-stat">
            <div class="rs-stat-label">Verified Bilingual Corpus</div>
            <div class="rs-stat-value">{total:,}</div>
            <div class="rs-stat-sub">{by_lang.get('en', 15569):,} EN · {by_lang.get('ms', 9428):,} BM · {by_lang.get('mixed', 1028):,} Mixed</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Best Test Accuracy</div>
            <div class="rs-stat-value">{best_acc:.1f}%</div>
            <div class="rs-stat-sub">{BACKEND_SHORT_NAMES.get(winner, winner)} · Macro-F1 {best_f1:.4f}</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Malay Slang Standardized</div>
            <div class="rs-stat-value">{slang:,}</div>
            <div class="rs-stat-sub">SMS, Gen-Z &amp; reduplication tokens cleaned</div>
        </div>
    </div>
    """


def _build_live_result_html(
    sentiment: str,
    confidence: float,
    language: str,
    probs: dict[str, float],
    aspect_details: list[AspectSentimentDetail],
    explanation: str,
    model_backend: str,
) -> str:
    lang_label = LANGUAGE_FULL_NAMES.get(language, language)
    model_label = BACKEND_SHORT_NAMES.get(model_backend, model_backend)

    aspect_cards_html = []
    for d in aspect_details:
        if d.mentioned and d.sentiment:
            pill = _format_sentiment_pill(d.sentiment, d.sentiment.capitalize())
            clause_snip = d.evidence_clause or ""
            if len(clause_snip) > 85:
                clause_snip = clause_snip[:82] + "..."
            quote_html = (
                f'<div class="rs-aspect-quote">"{html.escape(clause_snip)}"</div>'
                if clause_snip
                else ""
            )
            conf_html = (
                f'<div class="rs-stat-sub" style="margin-top:6px;">'
                f'Confidence: {(d.sentiment_confidence or 0.0) * 100:.0f}%</div>'
            )
        else:
            pill = '<span class="rs-pill rs-pill-slate">Not mentioned</span>'
            quote_html = ""
            conf_html = ""

        aspect_cards_html.append(
            f"""
            <div class="rs-aspect">
                <div class="rs-aspect-title">{html.escape(d.display_name)}</div>
                {pill}
                {conf_html}
                {quote_html}
            </div>
            """
        )

    bar_rows_html = []
    for key, label, color in (
        ("positive", "Positive", "#10B981"),
        ("neutral", "Neutral", "#F59E0B"),
        ("negative", "Negative", "#EF4444"),
    ):
        pct = float(probs.get(key, 0.0)) * 100.0
        bar_rows_html.append(
            f"""
            <div class="rs-bar-row">
                <span style="color:#E2E8F0;font-weight:500;">{label}</span>
                <div class="rs-bar-track">
                    <div class="rs-bar-fill" style="width:{pct:.1f}%;background:{color};"></div>
                </div>
                <span style="text-align:right;color:#CBD5E1;font-variant-numeric:tabular-nums;">{pct:.1f}%</span>
            </div>
            """
        )

    clean_explanation = html.escape(explanation).replace("**", "")
    return f"""
    <div class="rs-card">
        <div class="rs-pill-row" style="justify-content:space-between;margin-bottom:14px;">
            <div class="rs-pill-row">
                <span style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">Analysis Result</span>
                {_format_sentiment_pill(sentiment, f"Overall: {sentiment.capitalize()} ({confidence * 100:.1f}%)")}
            </div>
            <div class="rs-pill-row">
                <span class="rs-pill rs-pill-blue">{html.escape(lang_label)}</span>
                <span class="rs-pill rs-pill-violet">{html.escape(model_label)}</span>
            </div>
        </div>

        <div class="rs-section-title">Aspect-Level Sentiment</div>
        <div class="rs-grid-4">
            {''.join(aspect_cards_html)}
        </div>

        <div class="rs-section-title" style="margin-top:18px;">Sentiment Confidence Breakdown</div>
        {''.join(bar_rows_html)}

        <div class="rs-explain">{clean_explanation}</div>
    </div>
    """


def _build_batch_summary_html(summary: dict[str, Any], source_name: str) -> str:
    return f"""
    <div class="rs-grid-3">
        <div class="rs-stat">
            <div class="rs-stat-label">Reviews Processed</div>
            <div class="rs-stat-value">{summary['total_reviews']:,}</div>
            <div class="rs-stat-sub">{html.escape(source_name)}</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Positive Share</div>
            <div class="rs-stat-value" style="color:#10B981;">{summary['positive_pct']:.1f}%</div>
            <div class="rs-stat-sub">{summary['positive_count']:,} positive · {summary['negative_count']:,} negative</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Top Complaint Aspect</div>
            <div class="rs-stat-value" style="color:#F59E0B;">{html.escape(summary['top_complained_aspect'].replace('Ambiance', 'Ambience'))}</div>
            <div class="rs-stat-sub">Most praised: {html.escape(summary['top_praised_aspect'].replace('Ambiance', 'Ambience'))}</div>
        </div>
    </div>
    """


def build_model_comparison_figure(metrics: dict[str, Any]) -> plt.Figure:
    """Create a clean dark-themed grouped bar chart comparing all trained models."""
    sm = metrics.get("sentiment_models", {})
    ordered = [
        ("xlm_roberta", "XLM-RoBERTa"),
        ("tfidf_logreg", "Logistic Reg."),
        ("tfidf_svm", "LinearSVC"),
        ("distilmbert", "DistilmBERT"),
    ]
    labels, accs, f1s, ms_f1s = [], [], [], []
    for k, name in ordered:
        if k not in sm:
            continue
        labels.append(name)
        accs.append(sm[k]["accuracy"] * 100.0)
        f1s.append(sm[k]["macro_f1"] * 100.0)
        ms_f1s.append(sm[k].get("per_language", {}).get("ms", {}).get("macro_f1", 0.0) * 100.0)

    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=120)
    fig.patch.set_facecolor("#121826")
    ax.set_facecolor("#121826")

    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, accs, width=w, label="Accuracy", color="#3B82F6")
    ax.bar(x, f1s, width=w, label="Macro-F1", color="#8B5CF6")
    ax.bar(x + w, ms_f1s, width=w, label="BM Macro-F1", color="#10B981")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E2E8F0", fontsize=9)
    ax.set_ylim(50, 86)
    ax.set_ylabel("Score (%)", color="#94A3B8", fontsize=9)
    ax.set_title("Test-Set Performance Comparison", color="#F8FAFC", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(axis="y", colors="#94A3B8", labelsize=8)
    ax.grid(axis="y", color="#1F2937", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")
    ax.legend(facecolor="#161E31", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def build_confusion_matrix_figure(metrics: dict[str, Any]) -> plt.Figure:
    """Create a dark-themed confusion matrix heatmap for the winning sentiment model."""
    sm = metrics.get("sentiment_models", {})
    winner = metrics.get("best_sentiment_model", "xlm_roberta")
    cm = np.array(sm.get(winner, {}).get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
    classes = ["Negative", "Neutral", "Positive"]

    fig, ax = plt.subplots(figsize=(4.8, 3.4), dpi=120)
    fig.patch.set_facecolor("#121826")
    ax.set_facecolor("#121826")

    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(classes, color="#E2E8F0", fontsize=9)
    ax.set_yticklabels(classes, color="#E2E8F0", fontsize=9)
    ax.set_xlabel("Predicted Label", color="#94A3B8", fontsize=9, labelpad=6)
    ax.set_ylabel("Actual Label", color="#94A3B8", fontsize=9, labelpad=6)
    ax.set_title(
        f"Confusion Matrix — {BACKEND_SHORT_NAMES.get(winner, winner)}",
        color="#F8FAFC",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    thresh = cm.max() * 0.55 if cm.max() > 0 else 1
    for i in range(3):
        for j in range(3):
            val = int(cm[i, j])
            txt_color = "#0B0F19" if val > thresh else "#F1F5F9"
            ax.text(j, i, f"{val:,}", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="#94A3B8", labelcolor="#94A3B8")
    fig.tight_layout()
    return fig


def _build_models_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    sm = metrics.get("sentiment_models", {})
    winner = metrics.get("best_sentiment_model", "xlm_roberta")
    rows = []
    for key in ("xlm_roberta", "tfidf_logreg", "tfidf_svm", "distilmbert"):
        if key not in sm:
            continue
        m = sm[key]
        rows.append(
            {
                "Model": BACKEND_SHORT_NAMES.get(key, key),
                "Role": "Winner (Default)" if key == winner else "Baseline",
                "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                "Precision": f"{m['macro_precision']:.4f}",
                "Recall": f"{m['macro_recall']:.4f}",
                "Macro-F1": f"{m['macro_f1']:.4f}",
                "EN F1": f"{m.get('per_language', {}).get('en', {}).get('macro_f1', 0.0):.4f}",
                "BM F1": f"{m.get('per_language', {}).get('ms', {}).get('macro_f1', 0.0):.4f}",
            }
        )
    return pd.DataFrame(rows)


def _build_datasets_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Dataset Source": "Malaysia Google Maps Reviews", "Language": "EN / BM / Manglish", "Reviews": "9,066"},
            {"Dataset Source": "Malaya Multilingual Sentiments", "Language": "Bahasa Melayu", "Reviews": "6,666"},
            {"Dataset Source": "Yelp Restaurant Reviews", "Language": "English", "Reviews": "4,497"},
            {"Dataset Source": "Malaysia TripAdvisor Reviews", "Language": "English / MY Dining", "Reviews": "3,777"},
            {"Dataset Source": "SemEval-2014 Restaurant ABSA", "Language": "English (Gold Aspects)", "Reviews": "2,019"},
        ]
    )


def _resolve_target_tabs(page_key: str) -> tuple[Any, Any]:
    """Return Gradio Tab selection updates for redirecting from the chatbot."""
    if page_key == "home":
        return gr.Tabs(selected="home"), gr.Tabs()
    if page_key == "live":
        return gr.Tabs(selected="analyzer"), gr.Tabs(selected="live")
    if page_key == "batch":
        return gr.Tabs(selected="analyzer"), gr.Tabs(selected="batch")
    if page_key == "about":
        return gr.Tabs(selected="about"), gr.Tabs()
    return gr.Tabs(selected="assistant"), gr.Tabs()


def build_gradio_app() -> gr.Blocks:
    """Construct and return the complete streamlined ReviewSense AI Gradio app."""
    eda = _load_json(EDA_SUMMARY_PATH)
    metrics = _load_json(MODEL_METRICS_PATH)
    active_backend = get_default_best_backend()
    active_model_label = BACKEND_SHORT_NAMES.get(active_backend, active_backend)
    demo_df = build_sample_demo_dataframe()

    with gr.Blocks(title="ReviewSense AI — Bilingual Restaurant Review NLP") as demo:
        # Session state (strictly grounded; starts empty)
        last_live_state = gr.State(value=None)
        last_batch_state = gr.State(value=None)

        # Clean Top Brand Bar
        gr.HTML(
            f"""
            <div class="rs-brand">
                <div class="rs-brand-left">
                    <span style="font-size:1.5rem;">🍽️</span>
                    <div>
                        <div class="rs-brand-title">ReviewSense AI</div>
                        <div class="rs-brand-sub">Bilingual Restaurant Review Sentiment &amp; Aspect Analysis</div>
                    </div>
                </div>
                <span class="rs-pill rs-pill-blue">Active engine: {html.escape(active_model_label)}</span>
            </div>
            """
        )

        with gr.Tabs(selected="home", elem_id="main_tabs") as main_tabs:
            # -----------------------------------------------------------------
            # 1. HOME
            # -----------------------------------------------------------------
            with gr.Tab("Home", id="home"):
                gr.HTML(_build_home_hero_html(eda, metrics))

                with gr.Row():
                    home_go_live = gr.Button("Analyze a Review", variant="primary", size="lg")
                    home_go_chat = gr.Button("Ask AI Assistant", size="lg")
                    home_go_about = gr.Button("About & Models", size="lg")

                gr.HTML(
                    """
                    <div class="rs-grid-3" style="margin-top:18px;">
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">⚡ Review Analyzer</div>
                            <div style="font-size:0.87rem;color:#94A3B8;line-height:1.5;">
                                Paste a single review or upload a CSV to get overall sentiment,
                                detected language, and aspect-level opinions for Food, Service, Price, and Ambience.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">💬 AI Assistant</div>
                            <div style="font-size:0.87rem;color:#94A3B8;line-height:1.5;">
                                Ask common questions about ReviewSense AI, our models, datasets,
                                or jump directly to any section of the portal with one click.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">📊 About &amp; Models</div>
                            <div style="font-size:0.87rem;color:#94A3B8;line-height:1.5;">
                                Review our BAXI 3413 NLP pipeline, 5 open datasets, 4-model benchmark
                                comparison, confusion matrix, and system limitations.
                            </div>
                        </div>
                    </div>
                    """
                )

            # -----------------------------------------------------------------
            # 2. REVIEW ANALYZER (Live Analyzer + Batch CSV)
            # -----------------------------------------------------------------
            with gr.Tab("Review Analyzer", id="analyzer"):
                with gr.Tabs(selected="live") as analyzer_tabs:
                    # 2A. Live Analyzer
                    with gr.Tab("Live Analyzer", id="live"):
                        gr.Markdown(
                            "Enter any restaurant review in **English**, **Bahasa Melayu**, or **Manglish**. "
                            "Language detection and sentiment modeling run automatically."
                        )

                        with gr.Row():
                            sample_btns = [
                                gr.Button(label, size="sm") for label, _ in QUICK_SAMPLES
                            ]

                        review_input = gr.Textbox(
                            label="Restaurant Review",
                            placeholder="Example: The food was delicious, but the service was terrible.",
                            lines=4,
                            value=QUICK_SAMPLES[0][1],
                        )

                        with gr.Row():
                            analyze_btn = gr.Button("Analyze Review", variant="primary", scale=2)
                            clear_btn = gr.Button("Clear", scale=1)

                        live_output_html = gr.HTML(
                            value='<div class="rs-card" style="color:#94A3B8;">Click <strong>Analyze Review</strong> to inspect sentiment and aspect results.</div>'
                        )

                    # 2B. Batch CSV
                    with gr.Tab("Batch CSV", id="batch"):
                        gr.Markdown(
                            "Upload a UTF-8 `.csv` file containing a review text column "
                            "(e.g., `review_text`, `text`, `review`, or `comment`) — or try our 10-review bilingual sample."
                        )
                        with gr.Row():
                            csv_upload = gr.File(
                                label="Upload CSV file",
                                file_types=[".csv"],
                                type="filepath",
                            )
                        with gr.Row():
                            batch_demo_btn = gr.Button("Run 10-Review Demo CSV", variant="secondary")
                            batch_run_btn = gr.Button("Analyze Uploaded CSV", variant="primary")

                        batch_summary_html = gr.HTML(value="")
                        batch_table = gr.Dataframe(
                            label="Analyzed Results",
                            interactive=False,
                            wrap=True,
                        )
                        batch_download = gr.File(label="Download Analyzed CSV", visible=False)

            # -----------------------------------------------------------------
            # 3. AI ASSISTANT / CHATBOT
            # -----------------------------------------------------------------
            with gr.Tab("AI Assistant", id="assistant"):
                gr.Markdown(
                    "Ask questions about **ReviewSense AI**, datasets, NLP techniques, or your analyzed reviews — "
                    "or type **`Analyze: <review>`** to test a sentence directly in chat. "
                    "Click any redirect button below the reply to jump straight to that section."
                )

                chatbot = gr.Chatbot(
                    label="ReviewSense AI Assistant",
                    value=[
                        {
                            "role": "assistant",
                            "content": (
                                "Hi! I'm the **ReviewSense AI Assistant**. "
                                "Click any common question below or type your own — I can explain the project "
                                "and redirect you directly to the right section."
                            ),
                        }
                    ],
                    height=370,
                )

                with gr.Row():
                    chat_input = gr.Textbox(
                        label="Ask a question",
                        placeholder="Ask about ReviewSense AI, model accuracy, datasets, or type 'Analyze: ...'",
                        scale=5,
                        show_label=False,
                    )
                    chat_send_btn = gr.Button("Send", variant="primary", scale=1)

                # Dynamic redirect buttons updated after each chatbot reply
                with gr.Row():
                    redir_home_btn = gr.Button("🏠 Go to Home", size="sm")
                    redir_live_btn = gr.Button("⚡ Go to Live Analyzer", size="sm")
                    redir_batch_btn = gr.Button("📄 Go to Batch CSV", size="sm")
                    redir_about_btn = gr.Button("📊 Go to About & Models", size="sm")

                gr.Markdown("**Common Questions (click to ask):**")
                starter_items = list(STARTER_SUGGESTIONS.items())
                starter_btns: list[tuple[gr.Button, str]] = []
                for row_start in range(0, len(starter_items), 3):
                    with gr.Row():
                        for label, full_q in starter_items[row_start : row_start + 3]:
                            btn = gr.Button(label, size="sm")
                            starter_btns.append((btn, full_q))

                clear_chat_btn = gr.Button("Clear Chat", size="sm", variant="secondary")

            # -----------------------------------------------------------------
            # 4. ABOUT & MODELS
            # -----------------------------------------------------------------
            with gr.Tab("About & Models", id="about"):
                gr.HTML(
                    """
                    <div class="rs-card">
                        <h3 style="margin-top:0;color:#F8FAFC;">About ReviewSense AI</h3>
                        <p style="color:#CBD5E1;line-height:1.6;margin-bottom:0;">
                            <strong>ReviewSense AI</strong> is a bilingual restaurant review analysis portal developed for
                            <strong>BAXI 3413 — Natural Language Processing</strong> (UTeM, Semester 1 2026/2027).
                            It processes formal and informal reviews in <strong>English</strong>, <strong>Bahasa Melayu</strong>,
                            and <strong>Malaysian Manglish</strong> to predict overall 3-class sentiment
                            (<em>Positive / Neutral / Negative</em>) and clause-level aspect sentiment for
                            <strong>Food, Service, Price, and Ambience</strong>.
                        </p>
                    </div>
                    <div class="rs-grid-3">
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">1. Text Pre-Processing</div>
                            <div style="font-size:0.86rem;color:#94A3B8;line-height:1.5;">
                                URL/mention cleaning, elongation reduction, Malay numeral-2 reduplication expansion
                                (<code>sedap2</code> → <code>sedap-sedap</code>), SMS/Gen-Z slang normalization
                                (<code>mknan</code>, <code>bishe</code>, <code>dorg</code>, <code>padu</code>),
                                and negation preservation.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">2. Features &amp; Modeling</div>
                            <div style="font-size:0.86rem;color:#94A3B8;line-height:1.5;">
                                Compares Classical ML (<strong>70k word+char TF-IDF</strong> with Logistic Regression
                                and Calibrated LinearSVC) against Multilingual Transformers
                                (<strong>12-layer XLM-RoBERTa</strong> &amp; <strong>6-layer DistilmBERT</strong>).
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F8FAFC;margin-bottom:6px;">3. Discourse &amp; Aspects</div>
                            <div style="font-size:0.86rem;color:#94A3B8;line-height:1.5;">
                                Uses contrastive discourse markers (<code>but</code>, <code>tapi</code>, <code>however</code>)
                                to split mixed reviews into clauses so <em>Food: Positive</em> and <em>Service: Negative</em>
                                are scored independently.
                            </div>
                        </div>
                    </div>
                    """
                )

                gr.Markdown("### 5 Open Datasets (26,025 Deduplicated Reviews)")
                gr.Dataframe(value=_build_datasets_dataframe(), interactive=False)

                gr.Markdown("### Model Performance Benchmark (3,904 Held-Out Test Reviews)")
                gr.Dataframe(value=_build_models_dataframe(metrics), interactive=False)

                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Plot(
                            value=build_model_comparison_figure(metrics),
                            label="Overall & Bahasa Melayu Comparison",
                        )
                    with gr.Column(scale=2):
                        gr.Plot(
                            value=build_confusion_matrix_figure(metrics),
                            label="Winning Model Confusion Matrix",
                        )

                gr.HTML(
                    """
                    <div class="rs-grid-3" style="grid-template-columns:1fr 1fr;margin-top:8px;">
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#10B981;margin-bottom:6px;">System Strengths</div>
                            <ul style="color:#CBD5E1;font-size:0.87rem;line-height:1.6;margin:0;padding-left:18px;">
                                <li>Handles English, Bahasa Melayu, SMS slang, and Manglish in one unified pipeline.</li>
                                <li>Zero-leakage 70/15/15 split across 26,025 real reviews from 5 open sources.</li>
                                <li>Clause-level aspect scoring separates mixed praise and complaints cleanly.</li>
                                <li>Automatically selects the best available model on GPU or CPU environments.</li>
                            </ul>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div style="font-weight:600;color:#F59E0B;margin-bottom:6px;">Known Limitations</div>
                            <ul style="color:#CBD5E1;font-size:0.87rem;line-height:1.6;margin:0;padding-left:18px;">
                                <li>Implicit sarcasm and irony remain difficult for 3-class sentiment classifiers.</li>
                                <li>Part of the Bahasa Melayu corpus includes general consumer commentary.</li>
                                <li>Rare regional dialect spellings outside the slang lexicon rely on subword fallback.</li>
                                <li>Free CPU cloud hosts run fast TF-IDF baselines (~70.5%) instead of 1.05 GB XLM-RoBERTa.</li>
                            </ul>
                        </div>
                    </div>
                    """
                )

        # ---------------------------------------------------------------------
        # EVENT HANDLERS
        # ---------------------------------------------------------------------
        def _go_home():
            return _resolve_target_tabs("home")

        def _go_live():
            return _resolve_target_tabs("live")

        def _go_batch():
            return _resolve_target_tabs("batch")

        def _go_chat():
            return gr.Tabs(selected="assistant"), gr.Tabs()

        def _go_about():
            return _resolve_target_tabs("about")

        # Home navigation
        home_go_live.click(_go_live, outputs=[main_tabs, analyzer_tabs])
        home_go_chat.click(_go_chat, outputs=[main_tabs, analyzer_tabs])
        home_go_about.click(_go_about, outputs=[main_tabs, analyzer_tabs])

        # Chatbot redirect buttons
        redir_home_btn.click(_go_home, outputs=[main_tabs, analyzer_tabs])
        redir_live_btn.click(_go_live, outputs=[main_tabs, analyzer_tabs])
        redir_batch_btn.click(_go_batch, outputs=[main_tabs, analyzer_tabs])
        redir_about_btn.click(_go_about, outputs=[main_tabs, analyzer_tabs])

        # Live Analyzer
        for btn, (_, sample_text) in zip(sample_btns, QUICK_SAMPLES):
            btn.click(lambda t=sample_text: t, outputs=[review_input])

        def _run_live(text: str):
            clean = (text or "").strip()
            if not clean:
                return (
                    '<div class="rs-card" style="color:#F59E0B;">Please enter a restaurant review or click one of the sample buttons above.</div>',
                    None,
                )
            analyzer = get_analyzer()
            res = analyzer.analyze(clean)
            details = infer_aspect_sentiments(res, analyzer, aspect_threshold=FIXED_ASPECT_THRESHOLD)
            explanation = build_result_explanation(res, details)
            payload = {
                "result": res.to_dict(),
                "aspects": [d.to_dict() for d in details],
                "explanation": explanation,
            }
            card = _build_live_result_html(
                sentiment=res.sentiment,
                confidence=res.sentiment_confidence,
                language=res.language,
                probs=res.sentiment_probabilities,
                aspect_details=details,
                explanation=explanation,
                model_backend=res.model_backend,
            )
            return card, payload

        analyze_btn.click(_run_live, inputs=[review_input], outputs=[live_output_html, last_live_state])
        review_input.submit(_run_live, inputs=[review_input], outputs=[live_output_html, last_live_state])
        clear_btn.click(
            lambda: (
                "",
                '<div class="rs-card" style="color:#94A3B8;">Cleared. Enter a review and click <strong>Analyze Review</strong>.</div>',
            ),
            outputs=[review_input, live_output_html],
        )

        # Batch CSV Analyzer
        def _execute_batch(df: pd.DataFrame, source_name: str):
            text_col = str(df.columns[0])
            for col in df.columns:
                if col.lower() in ("review_text", "text", "review", "comment", "feedback"):
                    text_col = col
                    break
            analyzer = get_analyzer()
            analyzed = analyze_dataframe_reviews(df=df, text_column=text_col, analyzer=analyzer)
            summary = summarize_batch_results(analyzed)

            out_csv = Path(tempfile.gettempdir()) / f"reviewsense_analyzed_{analyzer.backend}.csv"
            analyzed.to_csv(out_csv, index=False, encoding="utf-8")

            display_cols = [
                c
                for c in (text_col, "detected_language", "predicted_sentiment", "sentiment_confidence", "detected_aspects")
                if c in analyzed.columns
            ]
            view_df = analyzed[display_cols].copy()
            view_df["sentiment_confidence"] = view_df["sentiment_confidence"].map(lambda v: f"{v * 100:.1f}%")
            payload = {"source_name": source_name, "text_column": text_col, "analyzed_df": analyzed, "summary": summary}

            return (
                _build_batch_summary_html(summary, source_name),
                view_df,
                gr.update(value=str(out_csv), visible=True),
                payload,
            )

        def _run_batch_demo():
            return _execute_batch(demo_df, "10-Review Bilingual Demo CSV")

        def _run_batch_upload(file_path: str | None):
            if not file_path:
                return (
                    '<div class="rs-card" style="color:#F59E0B;">Please upload a `.csv` file first, or click <strong>Run 10-Review Demo CSV</strong>.</div>',
                    pd.DataFrame(),
                    gr.update(visible=False),
                    None,
                )
            df = pd.read_csv(file_path)
            return _execute_batch(df, Path(file_path).name)

        batch_demo_btn.click(
            _run_batch_demo,
            outputs=[batch_summary_html, batch_table, batch_download, last_batch_state],
        )
        batch_run_btn.click(
            _run_batch_upload,
            inputs=[csv_upload],
            outputs=[batch_summary_html, batch_table, batch_download, last_batch_state],
        )

        # AI Assistant
        def _chat_respond(
            user_text: str,
            history: list[dict[str, Any]],
            live_payload: dict[str, Any] | None,
            batch_payload: dict[str, Any] | None,
        ):
            prompt = (user_text or "").strip()
            if not prompt:
                return history, ""

            ctx = AssistantContext(
                eda_summary=eda,
                eval_metrics=metrics,
                active_backend=get_default_best_backend(),
                aspect_threshold=FIXED_ASPECT_THRESHOLD,
                last_live_payload=live_payload,
                last_batch_payload=batch_payload,
            )
            needs_inline = prompt.lower().startswith(("analyze:", "analyse:", "classify:", "test review:"))
            analyzer = get_analyzer() if needs_inline else None
            reply = answer_assistant_query(prompt, ctx=ctx, analyzer=analyzer)

            bot_md = reply.answer_markdown
            if reply.recommended_pages:
                links = ", ".join(f"**{label}**" for _, label, _ in reply.recommended_pages)
                bot_md += f"\n\n---\n*Quick redirect buttons below:* {links}"

            new_history = list(history or [])
            new_history.append({"role": "user", "content": prompt})
            new_history.append({"role": "assistant", "content": bot_md})
            return new_history, ""

        chat_send_btn.click(
            _chat_respond,
            inputs=[chat_input, chatbot, last_live_state, last_batch_state],
            outputs=[chatbot, chat_input],
        )
        chat_input.submit(
            _chat_respond,
            inputs=[chat_input, chatbot, last_live_state, last_batch_state],
            outputs=[chatbot, chat_input],
        )

        for btn, full_q in starter_btns:
            btn.click(
                lambda h, lp, bp, q=full_q: _chat_respond(q, h, lp, bp),
                inputs=[chatbot, last_live_state, last_batch_state],
                outputs=[chatbot, chat_input],
            )

        clear_chat_btn.click(
            lambda: [
                {
                    "role": "assistant",
                    "content": "Chat cleared! Ask me any question about **ReviewSense AI** or click a common question below.",
                }
            ],
            outputs=[chatbot],
        )

    return demo


def launch_gradio(share: bool = False, server_port: int = 7860) -> None:
    """Launch the ReviewSense AI Gradio portal."""
    demo = build_gradio_app()
    theme = gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="blue",
        neutral_hue="slate",
    )
    demo.launch(
        theme=theme,
        css=CUSTOM_CSS,
        server_port=server_port,
        share=share,
        inbrowser=True,
    )
