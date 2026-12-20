"""Batch CSV analyzer page — Bulk customer feedback upload, progress tracking, and export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import ASPECT_CATEGORIES
from src.nlp.aspect_sentiment import BACKEND_SHORT_NAMES
from src.ui.batch import (
     build_sample_demo_dataframe,
    summarize_batch_results,
)
from src.ui.charts import (
    render_aspect_sentiment_stacked_chart,
    render_sentiment_donut_chart,
)
from src.ui.components import render_page_header
from src.ui.state import get_cached_analyzer

render_page_header(
    title="Batch CSV analyzer",
    subtitle=(
        "Process hundreds or thousands of bilingual customer reviews in a single pass, "
        "visualize aspect-level praise and complaints, and export annotated predictions."
    ),
    badge_text="Bulk feedback pipeline",
    icon=":material/upload_file:",
)

selected_backend: str = st.session_state.selected_backend
aspect_threshold: float = float(st.session_state.aspect_threshold)
sample_df = build_sample_demo_dataframe()

# Upload & Format Specification Card
with st.container(border=True):
    u_left, u_right = st.columns([3, 2])
    with u_left:
        st.subheader("Upload review spreadsheet", icon=":material/csv:")
        uploaded_file = st.file_uploader(
            "Select a UTF-8 CSV file containing customer reviews",
            type=["csv"],
            key="batch_file_uploader",
        )
        use_sample = st.toggle(
            "Use built-in 10-review bilingual restaurant demo dataset",
            value=(uploaded_file is None),
            key="batch_use_demo_toggle",
        )

    with u_right:
        st.subheader("Supported CSV schema", icon=":material/fact_check:")
        st.caption(
            "- **Required**: One text column containing review sentences (e.g., `review_text`, `text`, `review`, or `comment`).\n"
            "- **Optional**: Metadata columns such as `review_id`, `outlet`, or `date` are preserved automatically in the exported CSV.\n"
            "- **Languages**: Mix English, Bahasa Melayu, and Manglish rows freely."
        )
        st.download_button(
            label="Download sample CSV template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="reviewsense_sample_template.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

source_df: pd.DataFrame | None = None
source_name = "10-review bilingual demo dataset"
if uploaded_file is not None:
    try:
        source_df = pd.read_csv(uploaded_file)
        source_name = uploaded_file.name
    except Exception as exc:
        st.error(
            f"Could not parse uploaded CSV file: {exc}",
            title="Invalid CSV format",
            icon=":material/error:",
        )
elif use_sample:
    source_df = sample_df

if source_df is not None and not source_df.empty:
    default_col_idx = 0
    for idx, col_name in enumerate(source_df.columns):
        if col_name.lower() in ("review_text", "text", "review", "comment", "feedback"):
            default_col_idx = idx
            break

    with st.container(border=True):
        c_sel, c_btn = st.columns([3, 1], vertical_alignment="bottom")
        with c_sel:
            text_col = st.selectbox(
                "Review text column to analyze",
                options=list(source_df.columns),
                index=default_col_idx,
                key="batch_text_col_select",
            )
        with c_btn:
            run_batch = st.button(
                "Run batch analysis",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                key="batch_run_btn",
            )

    if run_batch:
        working = source_df[
            source_df[text_col].notna()
            & (source_df[text_col].astype(str).str.strip() != "")
        ].reset_index(drop=True)

        if working.empty:
            st.warning(
                f"Column `{text_col}` contains no non-empty review strings.",
                title="No valid rows",
                icon=":material/warning:",
            )
        else:
            analyzer = get_cached_analyzer(selected_backend)
            analyzer.aspect_threshold = aspect_threshold

            total_rows = len(working)
            chunk_size = 64
            progress = st.progress(0, text="Initializing NLP inference engine...")
            all_results = []
            texts = working[text_col].astype(str).tolist()

            for start in range(0, total_rows, chunk_size):
                end = min(total_rows, start + chunk_size)
                all_results.extend(analyzer.analyze_batch(texts[start:end]))
                pct = int(round(100 * end / total_rows))
                progress.progress(
                    pct,
                    text=(
                        f"Analyzed {end:,} / {total_rows:,} reviews using "
                        f"{BACKEND_SHORT_NAMES.get(selected_backend, selected_backend)}..."
                    ),
                )
            progress.empty()

            analyzed_df = working.copy()
            analyzed_df["detected_language"] = [r.language for r in all_results]
            analyzed_df["language_confidence"] = [r.language_confidence for r in all_results]
            analyzed_df["predicted_sentiment"] = [r.sentiment for r in all_results]
            analyzed_df["sentiment_confidence"] = [r.sentiment_confidence for r in all_results]
            analyzed_df["prob_positive"] = [
                r.sentiment_probabilities["positive"] for r in all_results
            ]
            analyzed_df["prob_neutral"] = [
                r.sentiment_probabilities["neutral"] for r in all_results
            ]
            analyzed_df["prob_negative"] = [
                r.sentiment_probabilities["negative"] for r in all_results
            ]
            analyzed_df["aspect_tags"] = [
                [
                    ("Ambience" if c == "ambiance" else c.capitalize())
                    for c in r.detected_aspects
                ]
                for r in all_results
            ]
            analyzed_df["detected_aspects"] = [
                ", ".join(r.detected_aspects) if r.detected_aspects else "none"
                for r in all_results
            ]
            for cat in ASPECT_CATEGORIES:
                analyzed_df[f"aspect_{cat}"] = [
                    int(cat in r.detected_aspects) for r in all_results
                ]
                analyzed_df[f"prob_aspect_{cat}"] = [
                    r.aspect_probabilities[cat] for r in all_results
                ]
            analyzed_df["clean_text_tfidf"] = [r.clean_text_tfidf for r in all_results]
            analyzed_df["model_backend"] = [r.model_backend for r in all_results]

            summary = summarize_batch_results(analyzed_df)
            st.session_state.last_batch_payload = {
                "source_name": source_name,
                "text_column": text_col,
                "analyzed_df": analyzed_df,
                "summary": summary,
            }

if st.session_state.last_batch_payload is not None:
    payload = st.session_state.last_batch_payload
    analyzed_df = payload["analyzed_df"]
    summary = payload["summary"]

    st.space("xsmall")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Reviews processed",
        f"{summary['total_reviews']:,}",
        payload["source_name"][:28],
        border=True,
        height="stretch",
    )
    m2.metric(
        "Positive sentiment",
        f"{summary['positive_pct']:.1f}%",
        f"{summary['positive_count']:,} positive · {summary['negative_count']:,} negative",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Top praised aspect",
        summary["top_praised_aspect"].replace("Ambiance", "Ambience"),
        "Highest positive volume",
        border=True,
        height="stretch",
    )
    m4.metric(
        "Top complaint aspect",
        summary["top_complained_aspect"].replace("Ambiance", "Ambience"),
        "Highest negative volume",
        border=True,
        height="stretch",
    )

    ch1, ch2 = st.columns(2)
    with ch1.container(border=True, height="stretch"):
        st.markdown("**Batch sentiment distribution**")
        render_sentiment_donut_chart(
            positive=summary["positive_count"],
            neutral=summary["neutral_count"],
            negative=summary["negative_count"],
            key="batch_donut_chart",
        )
    with ch2.container(border=True, height="stretch"):
        st.markdown("**Aspect × sentiment distribution**")
        pretty_rows = [
            {
                **r,
                "aspect": "Ambience" if r["aspect"] == "Ambiance" else r["aspect"],
            }
            for r in summary["aspect_breakdown"]
        ]
        render_aspect_sentiment_stacked_chart(pretty_rows, key="batch_aspect_stacked")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Annotated review table", icon=":material/table_chart:")
            export_df = analyzed_df.drop(columns=["aspect_tags"], errors="ignore")
            st.download_button(
                label="Download analyzed CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"reviewsense_analyzed_{selected_backend}.csv",
                mime="text/csv",
                icon=":material/download:",
                type="primary",
                key="batch_export_csv_btn",
            )

        display_cols = [
            col
            for col in (
                payload["text_column"],
                "detected_language",
                "predicted_sentiment",
                "sentiment_confidence",
                "aspect_tags",
            )
            if col in analyzed_df.columns
        ]
        st.dataframe(
            analyzed_df[display_cols],
            column_config={
                "detected_language": st.column_config.TextColumn("Language"),
                "predicted_sentiment": st.column_config.TextColumn("Sentiment"),
                "sentiment_confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent"
                ),
                "aspect_tags": st.column_config.MultiselectColumn(
                    "Aspects",
                    options=["Food", "Service", "Price", "Ambience"],
                    color="auto",
                ),
            },
            hide_index=True,
            alt="Batch analyzed reviews showing detected language, predicted sentiment, confidence bar, and aspect badges",
        )
