"""Consistent Apache ECharts visualizations (`st.echarts_chart`) for ReviewSense AI.

All charts respect the `.streamlit/config.toml` dark SaaS palette, pass DataFrames
via `dataset.source` where supported, and provide descriptive accessible `alt=` text.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",
    "Neutral": "#F59E0B",
    "Negative": "#EF4444",
}


def render_sentiment_probability_chart(
    probabilities: dict[str, float],
    key: str = "live_sent_prob_chart",
) -> None:
    """Horizontal bar chart of 3-class sentiment probabilities (0-100%)."""
    rows = [
        {
            "Sentiment": label.capitalize(),
            "Confidence (%)": round(float(probabilities.get(label, 0.0)) * 100.0, 1),
        }
        for label in ("negative", "neutral", "positive")
    ]
    df = pd.DataFrame(rows)
    top_row = max(rows, key=lambda r: r["Confidence (%)"])

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
            "grid": {"left": 85, "right": 32, "top": 18, "bottom": 28},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "min": 0, "max": 100},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Confidence (%)",
                    "encode": {"x": "Confidence (%)", "y": "Sentiment"},
                    "itemStyle": {"color": "#3B82F6"},
                    "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                }
            ],
        },
        height=190,
        key=key,
        alt=(
            f"Sentiment probability distribution peaking at "
            f"{top_row['Sentiment']} ({top_row['Confidence (%)']}%)"
        ),
    )


def render_aspect_confidence_chart(
    aspect_probabilities: dict[str, float],
    threshold: float,
    key: str = "live_aspect_prob_chart",
) -> None:
    """Horizontal bar chart of Food, Service, Price, and Ambience detection scores."""
    label_map = {
        "ambiance": "Ambience",
        "price": "Price",
        "service": "Service",
        "food": "Food",
    }
    rows = [
        {
            "Aspect": pretty,
            "Score (%)": round(float(aspect_probabilities.get(k, 0.0)) * 100.0, 1),
        }
        for k, pretty in label_map.items()
    ]
    df = pd.DataFrame(rows)
    thresh_pct = round(threshold * 100.0, 1)
    above = [r["Aspect"] for r in rows if r["Score (%)"] >= thresh_pct]
    takeaway = (
        f"Aspect detection scores with {', '.join(above)} above {thresh_pct}% threshold"
        if above
        else f"Aspect detection scores, none exceeding {thresh_pct}% threshold"
    )

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
            "grid": {"left": 85, "right": 36, "top": 18, "bottom": 28},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "min": 0, "max": 100},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Score (%)",
                    "encode": {"x": "Score (%)", "y": "Aspect"},
                    "itemStyle": {"color": "#8B5CF6"},
                    "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                    "markLine": {
                        "symbol": "none",
                        "data": [{"xAxis": thresh_pct, "name": "Threshold"}],
                        "label": {"formatter": f"{thresh_pct:.0f}%"},
                    },
                }
            ],
        },
        height=210,
        key=key,
        alt=takeaway,
    )


def render_sentiment_donut_chart(
    positive: int,
    neutral: int,
    negative: int,
    key: str = "sentiment_donut",
) -> None:
    """Donut chart showing Positive, Neutral, and Negative review share."""
    df = pd.DataFrame(
        [
            {"Sentiment": "Positive", "Reviews": int(positive)},
            {"Sentiment": "Neutral", "Reviews": int(neutral)},
            {"Sentiment": "Negative", "Reviews": int(negative)},
        ]
    )
    total = max(1, positive + neutral + negative)
    pos_pct = round(100.0 * positive / total, 1)

    st.echarts_chart(
        {
            "color": ["#10B981", "#F59E0B", "#EF4444"],
            "tooltip": {"trigger": "item"},
            "legend": {"bottom": 0},
            "dataset": {"source": df},
            "series": [
                {
                    "type": "pie",
                    "radius": ["48%", "74%"],
                    "center": ["50%", "44%"],
                    "encode": {"itemName": "Sentiment", "value": "Reviews"},
                    "label": {"formatter": "{b}: {d}%"},
                }
            ],
        },
        height=290,
        key=key,
        alt=f"Sentiment distribution with {pos_pct}% positive reviews out of {total:,}",
    )


def render_aspect_sentiment_stacked_chart(
    aspect_rows: list[dict[str, Any]],
    key: str = "aspect_stacked_bar",
) -> None:
    """Stacked bar chart of Positive, Neutral, and Negative mentions per aspect."""
    df = pd.DataFrame(
        [
            {
                "Aspect": r.get("Aspect") or r.get("aspect", ""),
                "Positive": int(r.get("Positive", r.get("positive", 0))),
                "Neutral": int(r.get("Neutral", r.get("neutral", 0))),
                "Negative": int(r.get("Negative", r.get("negative", 0))),
            }
            for r in aspect_rows
        ]
    )
    top_aspect = (
        df.loc[(df["Positive"] + df["Neutral"] + df["Negative"]).idxmax(), "Aspect"]
        if not df.empty
        else "Food"
    )

    st.echarts_chart(
        {
            "color": ["#10B981", "#F59E0B", "#EF4444"],
            "tooltip": {"trigger": "axis"},
            "legend": {"bottom": 0},
            "grid": {"left": 52, "right": 20, "top": 20, "bottom": 42},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [
                {
                    "type": "bar",
                    "name": "Positive",
                    "stack": "total",
                    "encode": {"x": "Aspect", "y": "Positive"},
                },
                {
                    "type": "bar",
                    "name": "Neutral",
                    "stack": "total",
                    "encode": {"x": "Aspect", "y": "Neutral"},
                },
                {
                    "type": "bar",
                    "name": "Negative",
                    "stack": "total",
                    "encode": {"x": "Aspect", "y": "Negative"},
                },
            ],
        },
        height=290,
        key=key,
        alt=f"Aspect sentiment counts across Food, Service, Price, and Ambience, led by {top_aspect}",
    )


def render_model_metrics_comparison_chart(
    sentiment_models: dict[str, Any],
    key: str = "bench_metrics_chart",
) -> None:
    """Grouped bar chart comparing Accuracy, Precision, Recall, and Macro-F1 across models."""
    names = {
        "tfidf_svm": "LinearSVC",
        "tfidf_logreg": "Logistic Reg.",
        "distilmbert": "DistilmBERT",
        "xlm_roberta": "XLM-RoBERTa",
    }
    rows = []
    for k, label in names.items():
        if k not in sentiment_models:
            continue
        m = sentiment_models[k]
        rows.append(
            {
                "Model": label,
                "Accuracy": round(m["accuracy"] * 100.0, 2),
                "Precision": round(m["macro_precision"] * 100.0, 2),
                "Recall": round(m["macro_recall"] * 100.0, 2),
                "Macro-F1": round(m["macro_f1"] * 100.0, 2),
            }
        )
    df = pd.DataFrame(rows)
    best_row = max(rows, key=lambda r: r["Macro-F1"]) if rows else {"Model": "Transformer"}

    st.echarts_chart(
        {
            "color": ["#3B82F6", "#38BDF8", "#A78BFA", "#8B5CF6"],
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
            "legend": {"bottom": 0},
            "grid": {"left": 48, "right": 20, "top": 20, "bottom": 42},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 45, "max": 90},
            "series": [
                {"type": "bar", "name": col, "encode": {"x": "Model", "y": col}}
                for col in ("Accuracy", "Precision", "Recall", "Macro-F1")
            ],
        },
        height=310,
        key=key,
        alt=f"Model comparison showing {best_row['Model']} leading across Accuracy, Precision, Recall, and Macro-F1",
    )


def render_bilingual_f1_chart(
    sentiment_models: dict[str, Any],
    key: str = "bench_lang_f1_chart",
) -> None:
    """Grouped bar chart comparing English vs Bahasa Melayu Macro-F1 across models."""
    names = {
        "tfidf_svm": "LinearSVC",
        "tfidf_logreg": "Logistic Reg.",
        "distilmbert": "DistilmBERT",
        "xlm_roberta": "XLM-RoBERTa",
    }
    rows = []
    for k, label in names.items():
        if k not in sentiment_models:
            continue
        pl = sentiment_models[k].get("per_language", {})
        rows.append(
            {
                "Model": label,
                "English (en)": round(pl.get("en", {}).get("macro_f1", 0.0) * 100.0, 2),
                "Bahasa Melayu (ms)": round(
                    pl.get("ms", {}).get("macro_f1", 0.0) * 100.0, 2
                ),
            }
        )
    df = pd.DataFrame(rows)

    st.echarts_chart(
        {
            "color": ["#3B82F6", "#8B5CF6"],
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
            "legend": {"bottom": 0},
            "grid": {"left": 48, "right": 20, "top": 20, "bottom": 42},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 45, "max": 90},
            "series": [
                {
                    "type": "bar",
                    "name": "English (en)",
                    "encode": {"x": "Model", "y": "English (en)"},
                },
                {
                    "type": "bar",
                    "name": "Bahasa Melayu (ms)",
                    "encode": {"x": "Model", "y": "Bahasa Melayu (ms)"},
                },
            ],
        },
        height=310,
        key=key,
        alt="English versus Bahasa Melayu Macro-F1 across Classical ML and Multilingual Transformer models",
    )


def render_confusion_matrix_heatmap(
    cm: list[list[int]],
    model_label: str,
    key: str,
) -> None:
    """Render a 3x3 confusion matrix heatmap with exact cell counts."""
    classes = ["Negative", "Neutral", "Positive"]
    rows = []
    max_val = 1
    for actual_idx, actual_name in enumerate(classes):
        for pred_idx, pred_name in enumerate(classes):
            val = int(cm[actual_idx][pred_idx])
            max_val = max(max_val, val)
            rows.append(
                {
                    "Predicted": pred_name,
                    "Actual": actual_name,
                    "Count": val,
                }
            )
    df = pd.DataFrame(rows)

    st.echarts_chart(
        {
            "tooltip": {"position": "top"},
            "grid": {"left": 78, "right": 20, "top": 16, "bottom": 44},
            "dataset": {"source": df},
            "xAxis": {
                "type": "category",
                "data": classes,
                "name": "Predicted",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": {
                "type": "category",
                "data": classes,
                "inverse": True,
            },
            "visualMap": {
                "min": 0,
                "max": max_val,
                "show": False,
                "inRange": {
                    "color": ["#121826", "#1E2952", "#3B5BDB", "#6366F1", "#8B5CF6"]
                },
            },
            "series": [
                {
                    "type": "heatmap",
                    "encode": {"x": "Predicted", "y": "Actual", "value": "Count"},
                    "label": {"show": True},
                }
            ],
        },
        height=255,
        key=key,
        alt=f"Confusion matrix for {model_label} showing strongest counts along the true-positive diagonal",
    )
