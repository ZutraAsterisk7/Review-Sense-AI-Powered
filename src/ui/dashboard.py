"""Main multipage Streamlit application shell for ReviewSense AI."""

from __future__ import annotations

import streamlit as st

from config.settings import BASE_DIR
from src.ui.components import render_sidebar_shell
from src.ui.state import init_app_state


def render_dashboard() -> None:
    """Configure global chrome, brand logo, sidebar navigation, and execute active page."""
    st.set_page_config(
        page_icon=":material/analytics:",
        layout="wide",
    )

    logo_path = BASE_DIR / "assets" / "logo.svg"
    icon_path = BASE_DIR / "assets" / "icon.svg"
    if logo_path.exists() and icon_path.exists():
        st.logo(str(logo_path), icon_image=str(icon_path))

    init_app_state()

    page = st.navigation(
        [
            st.Page(
                "app_pages/home.py",
                title="Home",
                icon=":material/home:",
                default=True,
                help="Platform overview, verified corpus benchmarks, and quick navigation cards.",
            ),
            st.Page(
                "app_pages/live_analyzer.py",
                title="Live Analyzer",
                icon=":material/psychology:",
                help="Analyze single English, Bahasa Melayu, or Manglish reviews with aspect-level sentiment.",
            ),
            st.Page(
                "app_pages/batch_analyzer.py",
                title="Batch Analyzer",
                icon=":material/upload_file:",
                help="Upload CSV review files, monitor batch inference progress, and download annotated results.",
            ),
            st.Page(
                "app_pages/insights.py",
                title="Insights Dashboard",
                icon=":material/insights:",
                help="Explore sentiment distributions, aspect breakdowns, praise, and complaints with filters.",
            ),
            st.Page(
                "app_pages/benchmark.py",
                title="Model Performance",
                icon=":material/leaderboard:",
                help="Compare XLM-RoBERTa, DistilmBERT, Logistic Regression, and LinearSVC metrics and confusion matrices.",
            ),
            st.Page(
                "app_pages/assistant.py",
                title="AI Assistant",
                icon=":material/forum:",
                help="Conversational portal guide and evidence-grounded Q&A over analyzed reviews.",
            ),
            st.Page(
                "app_pages/methodology.py",
                title="About & Methodology",
                icon=":material/menu_book:",
                help="System architecture, NLP preprocessing techniques, datasets, and project limitations.",
            ),
        ],
        position="sidebar",
    )

    render_sidebar_shell()
    page.run()
