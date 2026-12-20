"""Insights dashboard page — Corpus-wide & batch consumer intelligence with filters."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import ASPECT_CATEGORIES
from src.nlp.aspect_sentiment import ASPECT_DISPLAY_NAMES
from src.ui.charts import (
    render_aspect_sentiment_stacked_chart,
    render_sentiment_donut_chart,
)
from src.ui.components import render_page_header
from src.ui.state import compute_filtered_insights, load_corpus_dataframe

LANG_LABELS: dict[str, str] = {
    "en": "English (en)",
    "ms": "Bahasa Melayu (ms)",
    "mixed": "Manglish / Mixed",
}

render_page_header(
    title="Insights dashboard",
    subtitle=(
        "Explore verified consumer sentiment patterns, aspect frequency distributions, "
        "praise themes, and recurring complaints across bilingual reviews."
    ),
    badge_text="Consumer analytics",
    icon=":material/insights:",
)

corpus_df = load_corpus_dataframe()
corpus_label = f"Verified {len(corpus_df):,}-review corpus" if not corpus_df.empty else "Verified bilingual corpus"
has_batch = st.session_state.get("last_batch_payload") is not None

source_mode = corpus_label
if has_batch:
    source_mode = st.segmented_control(
        "Analytics data source",
        options=[corpus_label, "Latest analyzed batch CSV"],
        default=corpus_label,
        key="insights_source_mode",
    ) or corpus_label

if source_mode == "Latest analyzed batch CSV" and has_batch:
    batch_payload = st.session_state.last_batch_payload
    b_df = batch_payload["analyzed_df"].copy()
    text_col = batch_payload["text_column"]
    active_df = pd.DataFrame(
        {
            "review_id": b_df.index.map(lambda i: f"BATCH_{i+1:04d}"),
            "text": b_df[text_col].astype(str),
            "language": b_df["detected_language"].astype(str),
            "sentiment": b_df["predicted_sentiment"].astype(str),
            "source_dataset": batch_payload["source_name"],
            **{
                f"aspect_{cat}": b_df[f"aspect_{cat}"].astype(int)
                for cat in ASPECT_CATEGORIES
            },
        }
    )
else:
    active_df = corpus_df

if active_df.empty:
    st.warning(
        "Preprocessed dataset not found on disk. Run `python scripts/preprocess_dataset.py`.",
        title="Dataset unavailable",
        icon=":material/warning:",
    )
    st.stop()

# Filter Toolbar Card
with st.container(border=True):
    f1, f2 = st.columns(2)
    with f1:
        selected_langs = st.pills(
            "Filter by language",
            options=["en", "ms", "mixed"],
            default=["en", "ms", "mixed"],
            selection_mode="multi",
            format_func=lambda k: LANG_LABELS.get(k, k),
            key="insights_lang_pills",
        )
    with f2:
        selected_sents = st.pills(
            "Filter by sentiment",
            options=["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
            selection_mode="multi",
            format_func=lambda s: s.capitalize(),
            key="insights_sent_pills",
        )

insights = compute_filtered_insights(
    df=active_df,
    languages=list(selected_langs),
    sentiments=list(selected_sents),
)

if insights["total"] == 0:
    st.info(
        "Adjust the language or sentiment filter pills above to inspect matching reviews.",
        title="No reviews match active filters",
        icon=":material/filter_alt_off:",
    )
    st.stop()

# Sentiment Distribution KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Matching reviews",
    f"{insights['total']:,}",
    f"Top topic: {insights['most_discussed_aspect']}",
    border=True,
    height="stretch",
)
c2.metric(
    "Positive share",
    f"{insights['positive_pct']:.1f}%",
    f"{insights['positive_count']:,} reviews",
    border=True,
    height="stretch",
)
c3.metric(
    "Neutral share",
    f"{insights['neutral_pct']:.1f}%",
    f"{insights['neutral_count']:,} reviews",
    border=True,
    height="stretch",
)
c4.metric(
    "Negative share",
    f"{insights['negative_pct']:.1f}%",
    f"{insights['negative_count']:,} reviews",
    border=True,
    height="stretch",
)

# Charts Row
ch_left, ch_right = st.columns(2)
with ch_left.container(border=True, height="stretch"):
    st.subheader("Sentiment distribution", icon=":material/pie_chart:")
    render_sentiment_donut_chart(
        positive=insights["positive_count"],
        neutral=insights["neutral_count"],
        negative=insights["negative_count"],
        key="insights_donut",
    )

with ch_right.container(border=True, height="stretch"):
    st.subheader("Aspect-level sentiment breakdown", icon=":material/bar_chart:")
    render_aspect_sentiment_stacked_chart(
        insights["aspect_rows"],
        key="insights_aspect_stacked",
    )

# Aspect Discussion Frequency Table
with st.container(border=True):
    st.subheader("Most frequently discussed aspects", icon=":material/topic:")
    aspect_table_rows = []
    for r in sorted(
        insights["aspect_rows"], key=lambda x: x["Mentions"], reverse=True
    ):
        m = max(1, r["Mentions"])
        aspect_table_rows.append(
            {
                "Aspect": r["Aspect"],
                "Total mentions": r["Mentions"],
                "Positive": r["Positive"],
                "Neutral": r["Neutral"],
                "Negative": r["Negative"],
                "Praise rate": r["Positive"] / m if r["Mentions"] > 0 else 0.0,
                "Complaint rate": r["Negative"] / m if r["Mentions"] > 0 else 0.0,
            }
        )
    st.dataframe(
        pd.DataFrame(aspect_table_rows),
        column_config={
            "Praise rate": st.column_config.ProgressColumn(
                "Praise rate", min_value=0.0, max_value=1.0, format="percent"
            ),
            "Complaint rate": st.column_config.ProgressColumn(
                "Complaint rate", min_value=0.0, max_value=1.0, format="percent"
            ),
        },
        hide_index=True,
        alt="Aspect frequency table ranked by total mentions with praise and complaint rates",
    )

# Authentic Positive Feedback vs Common Complaints
fb_left, fb_right = st.columns(2)
with fb_left.container(border=True, height="stretch"):
    st.subheader("Positive customer feedback", icon=":material/thumb_up:")
    if insights["positive_examples"]:
        for ex in insights["positive_examples"]:
            lang_tag = ex["language"].upper()
            st.markdown(f":green-badge[{lang_tag}] *\"{ex['text']}\"*")
    else:
        st.caption("No positive reviews in current filter selection.")

with fb_right.container(border=True, height="stretch"):
    st.subheader("Common customer complaints", icon=":material/report_problem:")
    if insights["negative_examples"]:
        for ex in insights["negative_examples"]:
            lang_tag = ex["language"].upper()
            st.markdown(f":red-badge[{lang_tag}] *\"{ex['text']}\"*")
    else:
        st.caption("No negative reviews in current filter selection.")

# Sample Filtered Records Table
with st.container(border=True):
    st.subheader("Filtered review records", icon=":material/table_view:")
    sub_df = insights["filtered_df"].head(100).copy()
    sub_df["aspects"] = sub_df.apply(
        lambda r: [
            ASPECT_DISPLAY_NAMES[cat]
            for cat in ASPECT_CATEGORIES
            if int(r[f"aspect_{cat}"]) == 1
        ],
        axis=1,
    )
    st.dataframe(
        sub_df[["review_id", "language", "sentiment", "aspects", "text", "source_dataset"]],
        column_config={
            "aspects": st.column_config.MultiselectColumn(
                "Discussed aspects",
                options=["Food", "Service", "Price", "Ambience"],
                color="auto",
            )
        },
        hide_index=True,
        alt="Sample of filtered bilingual review records with language, sentiment, and aspect badges",
    )
