"""Reusable SaaS presentation components for ReviewSense AI."""

from __future__ import annotations

import streamlit as st

from src.nlp.analyzer import ReviewAnalysisResult, get_available_backends
from src.nlp.aspect_sentiment import (
    AspectSentimentDetail,
    BACKEND_SHORT_NAMES,
    LANGUAGE_FULL_NAMES,
)
from src.ui.charts import (
    render_aspect_confidence_chart,
    render_sentiment_probability_chart,
)
from src.ui.state import BACKEND_LABELS, get_hardware_badge_text

SENTIMENT_BADGE_CONFIG: dict[str, tuple[str, str]] = {
    "positive": ("green", ":material/thumb_up:"),
    "neutral": ("orange", ":material/horizontal_rule:"),
    "negative": ("red", ":material/thumb_down:"),
}

ASPECT_ICONS: dict[str, str] = {
    "food": ":material/restaurant:",
    "service": ":material/concierge:",
    "price": ":material/payments:",
    "ambiance": ":material/storefront:",
}


def render_page_header(
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    icon: str | None = None,
) -> None:
    """Render a consistent SaaS page header with optional accent pill badge."""
    if badge_text:
        st.badge(badge_text, icon=":material/auto_awesome:", color="violet")
    st.title(title, icon=icon)
    st.caption(subtitle)
    st.space("small")


def render_sidebar_shell() -> tuple[str, float]:
    """Render clean SaaS sidebar footer with collapsed Advanced settings expander."""
    hw = get_hardware_badge_text()
    current_backend = st.session_state.selected_backend
    short_model = BACKEND_SHORT_NAMES.get(current_backend, current_backend)

    with st.sidebar:
        st.caption("Bilingual consumer intelligence")
        st.markdown(
            f":violet-badge[:material/neurology: {short_model}] "
            f":blue-badge[:material/memory: {hw}]"
        )

        with st.expander("Advanced settings", icon=":material/tune:", expanded=False):
            options = list(get_available_backends())
            idx = (
                options.index(current_backend)
                if current_backend in options
                else 0
            )
            chosen_backend = st.selectbox(
                "NLP sentiment engine",
                options=options,
                index=idx,
                format_func=lambda k: BACKEND_LABELS.get(k, k),
                key="sidebar_backend_select",
            )
            st.session_state.selected_backend = chosen_backend

            chosen_thresh = st.slider(
                "Aspect detection threshold",
                min_value=0.30,
                max_value=0.80,
                value=float(st.session_state.aspect_threshold),
                step=0.05,
                key="sidebar_threshold_slider",
                help="Minimum confidence required to classify Food, Service, Price, or Ambience as discussed.",
            )
            st.session_state.aspect_threshold = float(chosen_thresh)
            st.caption(f"Compute runtime: {hw}")

    return st.session_state.selected_backend, float(st.session_state.aspect_threshold)


def render_prediction_results(
    result: ReviewAnalysisResult,
    aspect_details: list[AspectSentimentDetail],
    explanation: str,
    aspect_threshold: float,
    elapsed_ms: float,
) -> None:
    """Render the structured SaaS prediction result layout (Section 5 specification)."""
    sent_color, sent_icon = SENTIMENT_BADGE_CONFIG.get(
        result.sentiment, ("blue", ":material/analytics:")
    )
    model_display = BACKEND_SHORT_NAMES.get(result.model_backend, result.model_backend)
    lang_display = LANGUAGE_FULL_NAMES.get(result.language, result.language)

    # 1. Top executive summary card
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Prediction summary", icon=":material/verified:")
            st.badge(
                f"Overall: {result.sentiment.capitalize()}",
                icon=sent_icon,
                color=sent_color,
            )
            st.badge(
                f"{lang_display}",
                icon=":material/translate:",
                color="blue",
            )
            st.badge(
                f"{model_display} · {elapsed_ms:.1f} ms",
                icon=":material/bolt:",
                color="violet",
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Overall sentiment",
            result.sentiment.capitalize(),
            f"{result.sentiment_confidence * 100:.1f}% confidence",
            border=True,
            height="stretch",
        )
        c2.metric(
            "Detected language",
            lang_display.split(" (")[0],
            f"{result.language_confidence * 100:.0f}% signal match",
            border=True,
            height="stretch",
        )
        c3.metric(
            "Model engine",
            model_display.replace("TF-IDF + ", ""),
            f"Threshold {aspect_threshold:.2f}",
            border=True,
            height="stretch",
        )
        mentioned_count = sum(1 for d in aspect_details if d.mentioned)
        c4.metric(
            "Aspects detected",
            f"{mentioned_count} / 4",
            ", ".join(d.display_name for d in aspect_details if d.mentioned) or "General",
            border=True,
            height="stretch",
        )

    # 2. Aspect-level sentiment cards (Food, Service, Price, Ambience)
    st.subheader("Aspect-level sentiment", icon=":material/category:")
    aspect_cols = st.columns(4)
    for col, detail in zip(aspect_cols, aspect_details):
        icon = ASPECT_ICONS.get(detail.aspect, ":material/label:")
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {detail.display_name}**")
            if detail.mentioned:
                if detail.sentiment:
                    b_color, b_icon = SENTIMENT_BADGE_CONFIG.get(
                        detail.sentiment, ("gray", ":material/info:")
                    )
                    st.badge(
                        f"{detail.display_name}: {detail.sentiment.capitalize()}",
                        icon=b_icon,
                        color=b_color,
                    )
                    st.caption(
                        f"Detection: **{detail.detection_confidence * 100:.0f}%** · "
                        f"Polarity: **{(detail.sentiment_confidence or 0.0) * 100:.0f}%**"
                    )
                else:
                    st.badge(
                        "Mentioned · Sentiment unavailable",
                        icon=":material/info:",
                        color="orange",
                    )
                    st.caption(
                        f"Detection: **{detail.detection_confidence * 100:.0f}%** · "
                        "No independent sentiment evidence found."
                    )

                if detail.evidence_clause:
                    snippet = detail.evidence_clause
                    if len(snippet) > 78:
                        snippet = snippet[:75] + "..."
                    st.caption(f"*\"{snippet}\"*")

            else:
                st.badge(
                    "Not mentioned",
                    icon=":material/horizontal_rule:",
                    color="gray",
                )
                st.caption(
                    f"Detection score: {detail.detection_confidence * 100:.0f}% "
                    f"(below {aspect_threshold * 100:.0f}%)"
                )
    # 3. Confidence visualizations side-by-side
    viz_left, viz_right = st.columns(2)
    with viz_left.container(border=True, height="stretch"):
        st.markdown("**Sentiment probability breakdown**")
        render_sentiment_probability_chart(result.sentiment_probabilities)

    with viz_right.container(border=True, height="stretch"):
        st.markdown("**Aspect detection confidence**")
        render_aspect_confidence_chart(
            result.aspect_probabilities, threshold=aspect_threshold
        )

    # 4. Grounded natural-language explanation + token normalization inspector
    with st.container(border=True):
        st.markdown("**Analysis explanation**")
        st.markdown(explanation)

        with st.expander(
            "Inspect bilingual preprocessing & token normalization",
            icon=":material/data_object:",
        ):
            st.markdown(f"- **Original text**: `{result.raw_text}`")
            st.markdown(
                f"- **Transformer representation**: `{result.clean_text_transformer}`"
            )
            st.markdown(
                f"- **Normalized TF-IDF representation**: `{result.clean_text_tfidf}`"
            )
