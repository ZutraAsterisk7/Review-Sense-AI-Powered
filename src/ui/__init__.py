"""Streamlit user interface and batch review analytics package for ReviewSense AI."""

from src.ui.batch import (
    SAMPLE_DEMO_REVIEWS,
    analyze_dataframe_reviews,
    build_sample_demo_dataframe,
    summarize_batch_results,
)

__all__ = [
    "SAMPLE_DEMO_REVIEWS",
    "analyze_dataframe_reviews",
    "build_sample_demo_dataframe",
    "summarize_batch_results",
]
