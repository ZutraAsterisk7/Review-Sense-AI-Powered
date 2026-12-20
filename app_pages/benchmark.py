"""Model performance benchmark page — Side-by-side academic evaluation & confusion matrices."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.nlp.aspect_sentiment import ASPECT_DISPLAY_NAMES, BACKEND_SHORT_NAMES
from src.ui.charts import (
    render_bilingual_f1_chart,
    render_confusion_matrix_heatmap,
    render_model_metrics_comparison_chart,
)
from src.ui.components import render_page_header
from src.ui.state import BACKEND_LABELS, load_eval_metrics

metrics = load_eval_metrics()
splits_preview = metrics.get("splits", {}) if metrics else {}

render_page_header(
    title="Model performance",
    subtitle=(
        "Rigorous held-out test evaluation comparing 12-layer XLM-RoBERTa, 6-layer DistilmBERT, "
        f"and Classical TF-IDF baselines across {splits_preview.get('test', 3904):,} unseen bilingual reviews."
    ),
    badge_text="Verified test benchmark",
    icon=":material/leaderboard:",
)

if not metrics:
    st.warning(
        "Evaluation metrics not found. Run `python scripts/train_and_evaluate.py`.",
        title="Missing evaluation artifacts",
        icon=":material/warning:",
    )
    st.stop()

sent_models = metrics.get("sentiment_models", {})
winner_key = metrics.get("best_sentiment_model", "distilmbert")
win = sent_models.get(winner_key, {})
splits = metrics.get("splits", {})
aspect_eval = metrics.get("aspect_model", {})
gold_aspect = aspect_eval.get("human_annotated_semeval_test", {})
full_aspect = aspect_eval.get("overall_test", {})
tx_meta = metrics.get("transformer_training", {})

# Winner Highlight Banner Card
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge("Best performing model", icon=":material/emoji_events:", color="green")
        st.badge(
            f"Hardware: {tx_meta.get('device_used', 'GPU')}",
            icon=":material/memory:",
            color="blue",
        )
        st.badge(
            f"Held-out test set: {splits.get('test', 1978):,} unseen reviews",
            icon=":material/verified:",
            color="violet",
        )

    st.subheader(
        f"Winner: {BACKEND_SHORT_NAMES.get(winner_key, winner_key)}",
        icon=":material/workspace_premium:",
    )
    st.caption(
        f"Selected objectively by highest held-out test Macro-F1 across `{splits.get('test', 0):,}` "
        "unseen reviews spanning all five open datasets (SemEval-2014, Yelp, Malaya, Malaysia Google Reviews, and Malaysia TripAdvisor)."
    )

    w1, w2, w3, w4 = st.columns(4)
    w1.metric(
        "Test accuracy",
        f"{win.get('accuracy', 0) * 100:.2f}%",
        f"Weighted-F1 {win.get('weighted_f1', 0):.4f}",
        border=True,
        height="stretch",
    )
    w2.metric(
        "Test Macro-F1",
        f"{win.get('macro_f1', 0):.4f}",
        f"Precision {win.get('macro_precision', 0):.4f} · Recall {win.get('macro_recall', 0):.4f}",
        border=True,
        height="stretch",
    )
    w3.metric(
        "Bahasa Melayu Macro-F1",
        f"{win.get('per_language', {}).get('ms', {}).get('macro_f1', 0):.4f}",
        f"English Macro-F1 {win.get('per_language', {}).get('en', {}).get('macro_f1', 0):.4f}",
        border=True,
        height="stretch",
    )
    w4.metric(
        "Gold aspect Macro-F1",
        f"{gold_aspect.get('macro_f1', 0):.4f}",
        f"{gold_aspect.get('samples', 317)} human-annotated SemEval rows",
        border=True,
        height="stretch",
    )

# Side-by-Side Comparison Charts
ch1, ch2 = st.columns(2)
with ch1.container(border=True, height="stretch"):
    st.subheader("Overall sentiment metrics (%)", icon=":material/equalizer:")
    render_model_metrics_comparison_chart(sent_models)

with ch2.container(border=True, height="stretch"):
    st.subheader("English vs. Bahasa Melayu Macro-F1 (%)", icon=":material/translate:")
    render_bilingual_f1_chart(sent_models)

# Complete Model Comparison Table
with st.container(border=True):
    st.subheader("Complete 3-class sentiment benchmark", icon=":material/table_chart:")
    bench_rows = []
    model_keys = [
        k for k in ("xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm") if k in sent_models
    ]
    for key in model_keys:
        m = sent_models[key]
        bench_rows.append(
            {
                "Architecture": BACKEND_LABELS.get(key, key),
                "Winner": "Best" if key == winner_key else "Baseline",
                "Accuracy": m["accuracy"],
                "Precision (Macro)": m["macro_precision"],
                "Recall (Macro)": m["macro_recall"],
                "Macro-F1": m["macro_f1"],
                "English Macro-F1": m["per_language"].get("en", {}).get("macro_f1", 0.0),
                "Bahasa Melayu Macro-F1": m["per_language"].get("ms", {}).get("macro_f1", 0.0),
                "Latency (ms/review)": m["inference_ms_per_review"],
                "Train time (s)": m.get("train_seconds", 0.0),
            }
        )
    st.dataframe(
        pd.DataFrame(bench_rows),
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "Precision (Macro)": st.column_config.NumberColumn(format="%.4f"),
            "Recall (Macro)": st.column_config.NumberColumn(format="%.4f"),
            "Macro-F1": st.column_config.ProgressColumn(
                "Macro-F1", min_value=0.0, max_value=1.0, format="%.4f"
            ),
            "English Macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Bahasa Melayu Macro-F1": st.column_config.NumberColumn(format="%.4f"),
        },
        hide_index=True,
        alt="Side-by-side comparison of XLM-RoBERTa, DistilmBERT, Logistic Regression, and LinearSVC across all evaluation metrics",
    )

# Separate English and Bahasa Melayu Evaluation Breakdown
with st.container(border=True):
    st.subheader(
        "Separate English and Bahasa Melayu evaluation",
        icon=":material/language:",
    )
    lang_eval_rows = []
    for lang_code, lang_name in (
        ("en", "English (en)"),
        ("ms", "Bahasa Melayu (ms)"),
        ("mixed", "Manglish / Mixed (en + ms)"),
    ):
        for key in ("xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm"):
            if key not in sent_models:
                continue
            pl = sent_models[key].get("per_language", {}).get(lang_code)
            if not pl:
                continue
            lang_eval_rows.append(
                {
                    "Language subset": lang_name,
                    "Test support": pl["support"],
                    "Model": BACKEND_SHORT_NAMES.get(key, key),
                    "Subset accuracy": pl["accuracy"],
                    "Subset Macro-F1": pl["macro_f1"],
                }
            )
    st.dataframe(
        pd.DataFrame(lang_eval_rows),
        column_config={
            "Subset accuracy": st.column_config.NumberColumn(format="percent"),
            "Subset Macro-F1": st.column_config.NumberColumn(format="%.4f"),
        },
        hide_index=True,
        alt="Per-language accuracy and Macro-F1 breakdown for English, Bahasa Melayu, and Mixed test subsets",
    )

# Confusion Matrices Row
st.subheader("Test-set confusion matrices", icon=":material/grid_on:")
active_cm_keys = [
    k for k in ("xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm") if k in sent_models
]
for start_i in range(0, len(active_cm_keys), 2):
    pair = active_cm_keys[start_i : start_i + 2]
    cm_cols = st.columns(len(pair))
    for col, key in zip(cm_cols, pair):
        title = BACKEND_SHORT_NAMES.get(key, key)
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            render_confusion_matrix_heatmap(
                cm=sent_models[key]["confusion_matrix"],
                model_label=title,
                key=f"cm_heatmap_{key}",
            )

# Multi-Label Aspect Detection Evaluation
asp_left, asp_right = st.columns(2)
with asp_left.container(border=True, height="stretch"):
    st.subheader(
        "Aspect detection — SemEval gold human test",
        icon=":material/verified_user:",
    )
    st.caption(
        f"Evaluated on `{gold_aspect.get('samples', 317)}` human-annotated restaurant sentences "
        f"(**Macro-F1: {gold_aspect.get('macro_f1', 0):.4f}**)."
    )
    gold_rows = [
        {
            "Aspect": ASPECT_DISPLAY_NAMES.get(cat, cat.capitalize()),
            "Precision": vals["precision"],
            "Recall": vals["recall"],
            "F1-Score": vals["f1"],
            "Support": vals["positive_support"],
        }
        for cat, vals in gold_aspect.get("per_aspect", {}).items()
    ]
    st.dataframe(
        pd.DataFrame(gold_rows),
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-Score": st.column_config.ProgressColumn(
                "F1-Score", min_value=0.0, max_value=1.0, format="%.4f"
            ),
        },
        hide_index=True,
        alt="Gold-standard SemEval restaurant aspect detection Precision, Recall, and F1 scores",
    )

with asp_right.container(border=True, height="stretch"):
    st.subheader(
        "Aspect detection — Full bilingual test set",
        icon=":material/checklist:",
    )
    st.caption(
        f"Evaluated across all `{full_aspect.get('samples', 1978):,}` bilingual test reviews "
        f"(**Macro-F1: {full_aspect.get('macro_f1', 0):.4f}**)."
    )
    full_rows = [
        {
            "Aspect": ASPECT_DISPLAY_NAMES.get(cat, cat.capitalize()),
            "Precision": vals["precision"],
            "Recall": vals["recall"],
            "F1-Score": vals["f1"],
            "Support": vals["positive_support"],
        }
        for cat, vals in full_aspect.get("per_aspect", {}).items()
    ]
    st.dataframe(
        pd.DataFrame(full_rows),
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-Score": st.column_config.ProgressColumn(
                "F1-Score", min_value=0.0, max_value=1.0, format="%.4f"
            ),
        },
        hide_index=True,
        alt="Full bilingual test-set aspect detection Precision, Recall, and F1 scores",
    )
