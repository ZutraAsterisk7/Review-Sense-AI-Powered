"""Home page — Product overview, verified statistics, and quick navigation hub."""

from __future__ import annotations

import streamlit as st

from src.nlp.aspect_sentiment import BACKEND_SHORT_NAMES
from src.ui.state import load_eda_summary, load_eval_metrics

eda = load_eda_summary()
metrics = load_eval_metrics()

total_reviews = int(eda.get("total_preprocessed_rows", 26025))
by_lang = eda.get("by_language", {"en": 15569, "ms": 9428, "mixed": 1028})
slang_norm = int(eda.get("cleaning_impact", {}).get("slang_tokens_normalized", 7212))

winner_key = metrics.get("best_sentiment_model", "xlm_roberta")
winner_stats = metrics.get("sentiment_models", {}).get(winner_key, {})
best_acc_pct = winner_stats.get("accuracy", 0.7643) * 100.0
best_f1 = winner_stats.get("macro_f1", 0.7486)
gold_aspect_f1 = (
    metrics.get("aspect_model", {})
    .get("human_annotated_semeval_test", {})
    .get("macro_f1", 0.8330)
)

# Hero Product Introduction Card
with st.container(border=True):
    st.markdown(
        ":violet-badge[:material/auto_awesome: Bilingual NLP Platform] "
        ":blue-badge[:material/translate: English · Bahasa Melayu · Manglish] "
        ":green-badge[:material/verified: Production-Trained Models]"
    )
    st.title("ReviewSense AI")
    st.markdown(
        "**Bilingual Intelligent Restaurant Review Analysis and Consumer Insights System.**  \n"
        "Transform unstructured dining feedback across **English**, **Bahasa Melayu**, and "
        "**Malaysian Manglish** into structured sentiment polarity, clause-level aspect "
        "opinions (**Food, Service, Price, Ambience**), and actionable consumer intelligence."
    )
    st.space("xsmall")
    with st.container(horizontal=True):
        if st.button(
            "Analyze a review",
            icon=":material/bolt:",
            type="primary",
            key="home_cta_live",
        ):
            st.switch_page("app_pages/live_analyzer.py")
        if st.button(
            "Analyze batch CSV",
            icon=":material/upload_file:",
            key="home_cta_batch",
        ):
            st.switch_page("app_pages/batch_analyzer.py")
        if st.button(
            "Explore insights",
            icon=":material/insights:",
            key="home_cta_insights",
        ):
            st.switch_page("app_pages/insights.py")

st.space("small")
st.subheader("Verified platform benchmarks", icon=":material/analytics:")
st.caption(
    "All metrics below are computed directly from the deduplicated bilingual corpus and held-out test evaluation."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Verified bilingual reviews",
    f"{total_reviews:,}",
    f"{by_lang.get('en', 0):,} EN · {by_lang.get('ms', 0):,} BM · {by_lang.get('mixed', 0)} Mixed",
    border=True,
    height="stretch",
)
k2.metric(
    "Slang tokens standardized",
    f"{slang_norm:,}",
    "SMS & colloquial Malay normalized",
    border=True,
    height="stretch",
)
k3.metric(
    "Best sentiment accuracy",
    f"{best_acc_pct:.1f}%",
    f"Macro-F1 {best_f1:.4f} ({BACKEND_SHORT_NAMES.get(winner_key, winner_key)})",
    border=True,
    height="stretch",
)
k4.metric(
    "Aspect detection Macro-F1",
    f"{gold_aspect_f1:.3f}",
    "SemEval gold human-annotated test",
    border=True,
    height="stretch",
)

st.space("small")
st.subheader("Platform capabilities", icon=":material/apps:")

NAV_CARDS = [
    (
        ":material/psychology:",
        "Live review analyzer",
        "Inspect real-time overall sentiment, language detection, and clause-level aspect sentiment for Food, Service, Price, and Ambience.",
        "Open live analyzer",
        "app_pages/live_analyzer.py",
        "nav_live",
    ),
    (
        ":material/upload_file:",
        "Batch CSV analyzer",
        "Upload customer feedback spreadsheets, track inference progress, review aspect breakdown tables, and export annotated CSVs.",
        "Open batch analyzer",
        "app_pages/batch_analyzer.py",
        "nav_batch",
    ),
    (
        ":material/insights:",
        "Insights dashboard",
        f"Explore sentiment distributions, top praised topics, and recurring consumer complaints across {total_reviews:,} filtered reviews.",
        "Open insights",
        "app_pages/insights.py",
        "nav_insights",
    ),
    (
        ":material/leaderboard:",
        "Model performance",
        "Compare 12-layer XLM-RoBERTa and DistilmBERT against TF-IDF + Logistic Regression and LinearSVC with confusion matrices and EN vs. BM scores.",
        "View benchmarks",
        "app_pages/benchmark.py",
        "nav_bench",
    ),
    (
        ":material/forum:",
        "AI assistant",
        "Ask questions about platform workflows, model evaluations, or your currently analyzed reviews backed strictly by session evidence.",
        "Ask assistant",
        "app_pages/assistant.py",
        "nav_assistant",
    ),
    (
        ":material/menu_book:",
        "About & methodology",
        "Review the bilingual NLP pipeline architecture, dataset provenance, model formulations, and documented research limitations.",
        "Read methodology",
        "app_pages/methodology.py",
        "nav_about",
    ),
]

for row_start in (0, 3):
    cols = st.columns(3)
    for col, (icon, title, desc, btn_label, target_page, key) in zip(
        cols, NAV_CARDS[row_start : row_start + 3]
    ):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            st.caption(desc)
            st.space("stretch")
            if st.button(btn_label, key=key, width="stretch"):
                st.switch_page(target_page)
