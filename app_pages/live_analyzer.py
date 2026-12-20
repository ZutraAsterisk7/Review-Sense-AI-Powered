"""Live review analyzer page — Single-review bilingual sentiment & aspect analysis."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import streamlit as st

from src.nlp import get_available_backends
from src.nlp.aspect_sentiment import (
    BACKEND_SHORT_NAMES,
    build_result_explanation,
    infer_aspect_sentiments,
)
from src.ui.components import render_page_header, render_prediction_results
from src.ui.state import BACKEND_LABELS, get_cached_analyzer

QUICK_SAMPLES: tuple[tuple[str, str, str], ...] = (
    (
        "Contrastive English",
        ":material/compare_arrows:",
        "The food was delicious, but the service was terrible.",
    ),
    (
        "Contrastive Bahasa Melayu",
        ":material/translate:",
        "Makanan dekat restoran ni sangat sedap dan harga berbaloi, tapi servis pekerja terlalu lambat.",
    ),
    (
        "Informal Malay SMS slang",
        ":material/sms:",
        "Mknn kt kdai ni x sdp langsung!! Meja kotor, hrga mhl gila & svs sgt lmbt...",
    ),
    (
        "Malaysian Manglish",
        ":material/merge_type:",
        "Nasi lemak and teh tarik memang sedap2 belaka, cozy place, tapi the service was super slow during lunch.",
    ),
    (
        "Gen-Z Malay slang",
        ":material/chat_bubble:",
        "aku rasa mknan ni bishe je tapi service dorg padu",
    ),
    (
        "Positive dining experience",
        ":material/thumb_up:",
        "Restoran sangat bersih dan selesa, layanan pekerja mesra, lauk semua segar dan amat berpatutan!",
    ),
)


def _load_sample(sample_text: str) -> None:
    st.session_state.live_review_text = sample_text


def _clear_input() -> None:
    st.session_state.live_review_text = ""


render_page_header(
    title="Live review analyzer",
    subtitle=(
        "Evaluate individual restaurant reviews in English, Bahasa Melayu, or Manglish "
        "for overall polarity and aspect-level sentiment across Food, Service, Price, and Ambience."
    ),
    badge_text="Real-time NLP inference",
    icon=":material/psychology:",
)

selected_backend: str = st.session_state.selected_backend
aspect_threshold: float = float(st.session_state.aspect_threshold)

# Sample Review Quick-Select Toolbar
st.caption("Load an example review:")
with st.container(horizontal=True):
    for idx, (label, icon, text_val) in enumerate(QUICK_SAMPLES):
        st.button(
            label,
            icon=icon,
            key=f"sample_btn_{idx}",
            on_click=_load_sample,
            args=(text_val,),
        )

# Input Workspace Card
with st.container(border=True):
    lang_choice = st.segmented_control(
        "Input language mode",
        options=["Auto-detect", "English", "Bahasa Melayu", "Manglish / Mixed"],
        default="Auto-detect",
        key="live_lang_mode_ctrl",
    )

    review_text = st.text_area(
        "Restaurant review text",
        key="live_review_text",
        height=130,
        placeholder="Paste or type a customer review in English, Bahasa Melayu, or Manglish...",
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        analyze_clicked = st.button(
            "Analyze review",
            icon=":material/bolt:",
            type="primary",
            key="live_analyze_submit",
        )
        compare_all = st.toggle(
            "Compare all trained models",
            value=False,
            key="live_compare_models_toggle",
        )
        st.button(
            "Clear",
            icon=":material/ink_eraser:",
            key="live_clear_btn",
            on_click=_clear_input,
        )

if analyze_clicked and not review_text.strip():
    st.warning(
        "Enter at least one word or select a sample review above before running analysis.",
        title="Empty review text",
        icon=":material/warning:",
    )

if review_text.strip():
    with st.spinner(
        f"Analyzing review with {BACKEND_SHORT_NAMES.get(selected_backend, selected_backend)}..."
    ):
        analyzer = get_cached_analyzer(selected_backend)
        t0 = time.perf_counter()
        result = analyzer.analyze(review_text)
        aspect_details = infer_aspect_sentiments(
            result=result,
            analyzer=analyzer,
            aspect_threshold=aspect_threshold,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        explanation = build_result_explanation(result, aspect_details)

    # Persist latest verified result in session state for the AI Assistant
    st.session_state.last_live_payload = {
        "result": result.to_dict(),
        "aspects": [d.to_dict() for d in aspect_details],
        "explanation": explanation,
    }

    expected_map = {
        "English": "en",
        "Bahasa Melayu": "ms",
        "Manglish / Mixed": "mixed",
    }
    if lang_choice in expected_map and expected_map[lang_choice] != result.language:
        st.caption(
            f":material/info: Note: You selected **{lang_choice}**, while lexical analysis "
            f"detected **`{result.language}`** ({result.language_confidence * 100:.0f}% signal match). "
            "Multilingual prediction ran across the full text without restriction."
        )

    st.space("xsmall")
    render_prediction_results(
        result=result,
        aspect_details=aspect_details,
        explanation=explanation,
        aspect_threshold=aspect_threshold,
        elapsed_ms=elapsed_ms,
    )

    if compare_all:
        st.space("xsmall")
        with st.container(border=True):
            st.subheader(
                "Cross-model consensus on this review",
                icon=":material/compare:",
            )
            cmp_rows: list[dict[str, Any]] = []
            for b_key in get_available_backends():
                b_analyzer = get_cached_analyzer(b_key)
                bt0 = time.perf_counter()
                b_res = b_analyzer.analyze(review_text)
                b_ms = (time.perf_counter() - bt0) * 1000.0
                cmp_rows.append(
                    {
                        "Model": BACKEND_LABELS.get(b_key, b_key),
                        "Predicted sentiment": b_res.sentiment.capitalize(),
                        "Confidence": b_res.sentiment_confidence,
                        "P(Positive)": b_res.sentiment_probabilities["positive"],
                        "P(Neutral)": b_res.sentiment_probabilities["neutral"],
                        "P(Negative)": b_res.sentiment_probabilities["negative"],
                        "Latency (ms)": round(b_ms, 2),
                    }
                )
            st.dataframe(
                pd.DataFrame(cmp_rows),
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="percent"
                    ),
                    "P(Positive)": st.column_config.NumberColumn(format="percent"),
                    "P(Neutral)": st.column_config.NumberColumn(format="percent"),
                    "P(Negative)": st.column_config.NumberColumn(format="percent"),
                },
                hide_index=True,
                alt="Comparison of XLM-RoBERTa, DistilmBERT, Logistic Regression, and LinearSVC predictions on the active review",
            )
