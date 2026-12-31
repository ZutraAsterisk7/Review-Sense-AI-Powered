"""Regal Heritage (Pearl Edition) luxury Gradio portal for ReviewSense AI.

Color System:
  - Luxury UI Chrome (Regal Heritage — Pearl Edition):
      * Pearl Canvas  : #F1E8D9 (page canvas), #FAF6EE (alabaster cards), #E6DAC7 (recessed tracks)
      * Midnight Navy : #0F1E33 (primary ink, primary buttons, active tabs)
      * Royal Gold    : #C5A059 / #B89043 (crisp borders & outlines), #8C6A24 (readable text gold), #F4E5C2 (champagne)
      * Ivory Stone   : #E8DFD1 / #DFD3C3 (warm accents)
  - Data Visualization Charts (About & Models):
      * High-clarity Blue (#2B8FD6), Green (#48B84E), Orange (#F27D16), and Red (#E5394E)
        with crisp Midnight Navy outlines on Alabaster Pearl canvas.

Typography:
  - Display / Brand : Cinzel & Cormorant Garamond (editorial luxury serif)
  - Body / UI       : Plus Jakarta Sans (high-contrast readable sans-serif)

Four Streamlined Portal Sections:
  1. Home            — Editorial overview, verified stats, and quick navigation.
  2. Review Analyzer — Live Analyzer (English & Bahasa Melayu) + Batch CSV inner tabs.
  3. AI Assistant    — Grounded chatbot with 10 common questions and keyword-driven
                       `navigate` / `redirect` page switching.
  4. About & Models  — Platform overview, 3 core capabilities, 5 open datasets,
                       4-model benchmark, and visual evaluation charts.
"""

from __future__ import annotations

import base64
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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from config.settings import (
    BASE_DIR,
    EDA_SUMMARY_PATH,
    MODEL_METRICS_PATH,
)
from src.nlp import ReviewSenseAnalyzer, get_default_best_backend
from src.nlp.aspect_sentiment import (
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
HEADER_IMAGE_PATH: Path = BASE_DIR / "assets" / "header_bg.jpg"

QUICK_SAMPLES: list[tuple[str, str]] = [
    (
        "English — Mixed Review",
        "The food was delicious, but the service was terrible.",
    ),
    (
        "English — Positive Dining",
        "The chicken satay was flavorful, prices were very reasonable, and the staff were attentive.",
    ),
    (
        "Bahasa Melayu — Mixed Review",
        "Makanan dekat restoran ni sangat sedap dan harga berbaloi, tapi servis pekerja terlalu lambat.",
    ),
    (
        "Bahasa Melayu — Positive Dining",
        "Restoran sangat bersih dan selesa, layanan pekerja mesra, lauk semua segar dan harga berpatutan!",
    ),
]

# High-contrast Regal Heritage sentiment pills on Pearl #F1E8D9
# (text_color, background_hex, border_hex, symbol)
SENTIMENT_STYLE: dict[str, tuple[str, str, str, str]] = {
    "positive": ("#0F1E33", "#F4E5C2", "#B89043", "✦"),
    "neutral": ("#1B2D45", "#EAE0CF", "#9A8B76", "◇"),
    "negative": ("#FAF6EE", "#0F1E33", "#C5A059", "▾"),
}

LUXURY_HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700&family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
"""

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700&family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root, .dark, body.dark, .gradio-container {
    /* Regal Heritage — Pearl Light Luxury Tokens */
    --rh-pearl: #F1E8D9;
    --rh-pearl-light: #FAF6EE;
    --rh-pearl-deep: #E5D9C4;
    --rh-ivory-stone: #DFD3C3;
    --rh-navy: #0F1E33;
    --rh-navy-soft: #263850;
    --rh-navy-muted: #4A5B70;
    --rh-gold: #C5A059;
    --rh-gold-bright: #D4AF6A;
    --rh-gold-deep: #8C6A24;

    /* Override Gradio tokens cleanly so OS dark mode never breaks Pearl */
    --body-background-fill: #F1E8D9 !important;
    --background-fill-primary: #FAF6EE !important;
    --background-fill-secondary: #F1E8D9 !important;
    --block-background-fill: #FAF6EE !important;
    --block-border-color: rgba(184, 144, 67, 0.55) !important;
    --block-border-width: 1.5px !important;
    --block-label-background-fill: #F4E6C6 !important;
    --block-label-border-color: #C5A059 !important;
    --block-label-text-color: #0F1E33 !important;
    --block-title-text-color: #0F1E33 !important;
    --panel-background-fill: #FAF6EE !important;
    --panel-border-color: rgba(184, 144, 67, 0.48) !important;
    --border-color-primary: rgba(184, 144, 67, 0.52) !important;
    --border-color-accent: #B89043 !important;
    --input-background-fill: #FFFDF9 !important;
    --input-background-fill-focus: #FFFFFF !important;
    --input-border-color: rgba(15, 30, 51, 0.28) !important;
    --input-border-color-focus: #0F1E33 !important;
    --input-placeholder-color: #64748B !important;
    --body-text-color: #0F1E33 !important;
    --body-text-color-subdued: #3B4C63 !important;
    --link-text-color: #8C6A24 !important;
    --link-text-color-hover: #0F1E33 !important;
    --color-accent: #B89043 !important;
    --color-accent-soft: rgba(197, 160, 89, 0.16) !important;
    --button-primary-background-fill: #0F1E33 !important;
    --button-primary-background-fill-hover: #C5A059 !important;
    --button-primary-border-color: #C5A059 !important;
    --button-primary-text-color: #FAF6EE !important;
    --button-secondary-background-fill: #FAF6EE !important;
    --button-secondary-background-fill-hover: #0F1E33 !important;
    --button-secondary-border-color: #B89043 !important;
    --button-secondary-text-color: #0F1E33 !important;
    --table-even-background-fill: #FAF6EE !important;
    --table-odd-background-fill: #F1E8D9 !important;
    --table-border-color: rgba(184, 144, 67, 0.35) !important;
    --table-row-focus: rgba(197, 160, 89, 0.20) !important;
    --font: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif !important;
}

html, body, .app, .main, .gradio-container {
    background: #F1E8D9 !important;
    background-color: #F1E8D9 !important;
    color: #0F1E33 !important;
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 20px 26px 46px 26px !important;
}

.gradio-container .prose,
.gradio-container .html-container,
.gradio-container .markdown {
    color: #0F1E33 !important;
}
.gradio-container h1,
.gradio-container h2,
.gradio-container h3 {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    color: #0F1E33 !important;
    letter-spacing: 0.01em;
}
.gradio-container h3 {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    margin-top: 14px !important;
    margin-bottom: 6px !important;
}
.gradio-container p, .gradio-container li, .gradio-container strong {
    color: #162840 !important;
}
.gradio-container code {
    background: #E9DEC9 !important;
    color: #0F1E33 !important;
    border: 1px solid #C5A059 !important;
    border-radius: 5px !important;
    padding: 1px 6px !important;
    font-weight: 600 !important;
}

/* ============================================================================
   GRAND CENTERED LUXURY HEADER — GUARANTEED CRISP READABILITY
   ============================================================================ */
.rs-luxury-header {
    position: relative;
    width: 100%;
    min-height: 255px;
    border-radius: 18px;
    overflow: hidden;
    background-size: cover;
    background-position: center 45%;
    border: 2px solid #C5A059;
    box-shadow: 0 18px 42px rgba(15, 30, 51, 0.22), 0 0 0 1px rgba(15, 30, 51, 0.14);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 18px;
}

.rs-luxury-header-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(
        180deg,
        rgba(11, 23, 40, 0.56) 0%,
        rgba(13, 27, 45, 0.72) 52%,
        rgba(11, 23, 40, 0.88) 100%
    );
}

.rs-luxury-header-frame {
    position: absolute;
    inset: 11px;
    border: 1.5px solid rgba(232, 207, 160, 0.52);
    border-radius: 11px;
    pointer-events: none;
}

.rs-luxury-header-content {
    position: relative;
    z-index: 2;
    text-align: center;
    padding: 34px 28px;
    max-width: 840px;
}

.rs-luxury-header .rs-ornament {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    margin-bottom: 10px;
    color: #F4E5C2 !important;
    font-size: 0.86rem;
    text-shadow: 0 1px 6px rgba(8, 17, 29, 0.95);
}
.rs-luxury-header .rs-ornament-star {
    color: #F4E5C2 !important;
}
.rs-luxury-header .rs-ornament-line {
    width: 54px;
    height: 1.5px;
    background: linear-gradient(90deg, transparent, #F4E5C2, transparent);
}

.rs-luxury-header .rs-header-eyebrow {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: #F4E5C2 !important;
    margin-bottom: 8px;
    text-shadow: 0 2px 10px rgba(8, 17, 29, 0.95);
}

.rs-luxury-header .rs-header-title {
    font-family: 'Cinzel', Georgia, serif !important;
    font-size: clamp(2.1rem, 4.3vw, 3.35rem) !important;
    font-weight: 700 !important;
    letter-spacing: 0.16em !important;
    color: #FAF6EE !important;
    margin: 0 !important;
    line-height: 1.12 !important;
    -webkit-text-stroke: 0.6px rgba(15, 30, 51, 0.75);
    text-shadow:
        0 2px 4px rgba(8, 17, 29, 0.95),
        0 6px 26px rgba(8, 17, 29, 0.85),
        0 0 28px rgba(197, 160, 89, 0.25);
}

.rs-luxury-header .rs-header-sub {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-style: italic;
    font-size: 1.28rem;
    font-weight: 600;
    color: #F1E8D9 !important;
    margin-top: 10px;
    letter-spacing: 0.03em;
    text-shadow: 0 2px 12px rgba(8, 17, 29, 0.95), 0 1px 3px rgba(8, 17, 29, 0.95);
}

.rs-luxury-header .rs-header-badge {
    display: inline-block;
    margin-top: 16px;
    padding: 7px 18px;
    border-radius: 999px;
    background: #0F1E33 !important;
    border: 1.5px solid #E8CFA0 !important;
    color: #FAF6EE !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.10em !important;
    text-transform: uppercase !important;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.48);
}

/* ============================================================================
   CENTERED LUXURY TAB NAVIGATION ON PEARL #F1E8D9
   ============================================================================ */
#main_tabs > .tab-nav,
#main_tabs > div > [role="tablist"] {
    display: flex !important;
    justify-content: center !important;
    flex-wrap: wrap !important;
    border-bottom: 1.5px solid rgba(184, 144, 67, 0.50) !important;
    gap: 8px !important;
    margin-bottom: 18px !important;
    padding-bottom: 6px !important;
    background: transparent !important;
}

.tabs > .tab-nav button,
button[role="tab"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.80rem !important;
    letter-spacing: 0.13em !important;
    text-transform: uppercase !important;
    color: #263850 !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    border: 1.5px solid transparent !important;
    background: transparent !important;
    transition: all 0.18s ease !important;
}
.tabs > .tab-nav button:hover,
button[role="tab"]:hover {
    color: #0F1E33 !important;
    background: #FAF6EE !important;
    border-color: rgba(184, 144, 67, 0.55) !important;
}
.tabs > .tab-nav button.selected,
button[role="tab"][aria-selected="true"] {
    color: #FAF6EE !important;
    background: #0F1E33 !important;
    border: 1.5px solid #C5A059 !important;
    box-shadow: 0 4px 14px rgba(15, 30, 51, 0.18) !important;
}
.tabs > .tab-nav button::after,
button[role="tab"]::after {
    display: none !important;
}

/* ============================================================================
   ALABASTER PEARL CARDS WITH CRISP GOLD & NAVY OUTLINES
   ============================================================================ */
.rs-card {
    background: #FAF6EE;
    border: 1.5px solid rgba(184, 144, 67, 0.55);
    border-radius: 14px;
    padding: 24px 26px;
    margin-bottom: 14px;
    box-shadow: 0 8px 24px rgba(15, 30, 51, 0.07);
    color: #0F1E33;
}

.rs-editorial-intro {
    text-align: center;
    background: #FAF6EE;
    border: 1.5px solid #C5A059;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 16px;
    box-shadow: 0 10px 28px rgba(15, 30, 51, 0.08), inset 0 0 0 4px rgba(241, 232, 217, 0.65);
}
.rs-editorial-intro h2 {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-size: 2.05rem !important;
    font-weight: 700 !important;
    color: #0F1E33 !important;
    margin: 8px 0 10px 0 !important;
    letter-spacing: 0.01em;
}
.rs-editorial-intro p {
    font-size: 0.96rem;
    line-height: 1.72;
    color: #243750 !important;
    max-width: 750px;
    margin: 0 auto;
}

.rs-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}
.rs-pill-row-center {
    justify-content: center;
    margin-bottom: 12px;
}

.rs-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 5px 13px;
    border-radius: 999px;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}
.rs-pill-gold {
    color: #0F1E33 !important;
    background: #F4E6C6 !important;
    border: 1.5px solid #B89043 !important;
}
.rs-pill-navy {
    color: #FAF6EE !important;
    background: #0F1E33 !important;
    border: 1.5px solid #C5A059 !important;
}
.rs-pill-ivory {
    color: #1B2D45 !important;
    background: #EFE6D6 !important;
    border: 1.5px solid rgba(15, 30, 51, 0.28) !important;
}
.rs-pill-muted {
    color: #4A5B70 !important;
    background: #EFE6D6 !important;
    border: 1px solid rgba(15, 30, 51, 0.22) !important;
}

/* Grids */
.rs-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin: 12px 0 18px 0;
}
.rs-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 12px;
}
.rs-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-top: 12px;
}
@media (max-width: 820px) {
    .rs-grid-3, .rs-grid-4, .rs-grid-2 { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 540px) {
    .rs-grid-3, .rs-grid-4, .rs-grid-2 { grid-template-columns: 1fr; }
}

/* KPI Stat Cards */
.rs-stat {
    position: relative;
    background: #FAF6EE;
    border: 1.5px solid rgba(184, 144, 67, 0.55);
    border-top: 3.5px solid #0F1E33;
    border-radius: 12px;
    padding: 20px 22px;
    text-align: center;
    box-shadow: 0 8px 22px rgba(15, 30, 51, 0.06);
}
.rs-stat-label {
    font-size: 0.72rem;
    color: #8C6A24;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-bottom: 8px;
}
.rs-stat-value {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 2.0rem;
    font-weight: 700;
    color: #0F1E33;
    line-height: 1.15;
}
.rs-stat-sub {
    font-size: 0.80rem;
    color: #3B4C63;
    margin-top: 8px;
    font-weight: 500;
}

/* Editorial Pillar Cards */
.rs-pillar-num {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 0.92rem;
    font-weight: 700;
    color: #8C6A24;
    letter-spacing: 0.14em;
    margin-bottom: 5px;
}
.rs-pillar-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.38rem;
    font-weight: 700;
    color: #0F1E33;
    margin-bottom: 8px;
}
.rs-pillar-body {
    font-size: 0.88rem;
    color: #243750;
    line-height: 1.62;
}

/* Aspect Cards */
.rs-aspect {
    background: #F4ECDD;
    border: 1.5px solid rgba(184, 144, 67, 0.50);
    border-radius: 12px;
    padding: 15px 16px;
}
.rs-aspect-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.22rem;
    font-weight: 700;
    color: #0F1E33;
    margin-bottom: 8px;
}
.rs-aspect-quote {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 0.96rem;
    color: #263850;
    font-style: italic;
    margin-top: 8px;
    line-height: 1.45;
}

/* Probability Bars */
.rs-bar-row {
    display: grid;
    grid-template-columns: 86px 1fr 56px;
    align-items: center;
    gap: 12px;
    margin: 10px 0;
    font-size: 0.88rem;
}
.rs-bar-track {
    width: 100%;
    height: 11px;
    border-radius: 999px;
    background: #E6DAC7;
    border: 1px solid rgba(15, 30, 51, 0.22);
    overflow: hidden;
}
.rs-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.rs-section-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: #8C6A24;
    margin: 18px 0 8px 0;
}

.rs-explain {
    background: #F4ECDD;
    border: 1px solid rgba(184, 144, 67, 0.45);
    border-left: 4px solid #0F1E33;
    border-radius: 0 10px 10px 0;
    padding: 13px 16px;
    color: #0F1E33;
    font-size: 0.91rem;
    line-height: 1.62;
    margin-top: 16px;
}

/* ============================================================================
   BUTTONS, INPUTS, LABELS, CHATBOT, PLOTS & TABLES — ZERO DARK-ON-DARK
   ============================================================================ */
button.primary {
    background: #0F1E33 !important;
    border: 1.5px solid #C5A059 !important;
    color: #FAF6EE !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    font-size: 0.80rem !important;
    border-radius: 10px !important;
    box-shadow: 0 6px 18px rgba(15, 30, 51, 0.20) !important;
    transition: all 0.16s ease !important;
}
button.primary:hover {
    background: #C5A059 !important;
    border-color: #0F1E33 !important;
    color: #0F1E33 !important;
    transform: translateY(-1px);
}

button.secondary {
    background: #FAF6EE !important;
    border: 1.5px solid #B89043 !important;
    color: #0F1E33 !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 8px rgba(15, 30, 51, 0.06) !important;
    transition: all 0.16s ease !important;
}
button.secondary:hover {
    background: #0F1E33 !important;
    border-color: #C5A059 !important;
    color: #FAF6EE !important;
}

textarea, input[type="text"] {
    background: #FFFDF9 !important;
    color: #0F1E33 !important;
    border: 1.5px solid rgba(15, 30, 51, 0.28) !important;
    border-radius: 10px !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: #0F1E33 !important;
    box-shadow: 0 0 0 2px rgba(197, 160, 89, 0.35) !important;
}

/* Crisp warm-gold Gradio block labels (never dark-on-dark) */
.block, .form {
    border-color: rgba(184, 144, 67, 0.48) !important;
}
.block > label,
label[data-testid="block-label"] {
    background: #F4E6C6 !important;
    color: #0F1E33 !important;
    border: 1px solid #C5A059 !important;
    font-weight: 700 !important;
}
.block > label span,
label[data-testid="block-label"] span {
    color: #0F1E33 !important;
    font-weight: 700 !important;
}

/* Clean file upload dropzone on Pearl */
.upload-container, [data-testid="file"] {
    background: #FAF6EE !important;
    color: #0F1E33 !important;
}
.upload-container *, [data-testid="file"] * {
    color: #0F1E33 !important;
}

/* Plot containers framed cleanly with Alabaster Pearl */
.plot-container, [data-testid="plot"] {
    background: #FAF6EE !important;
    border-radius: 14px !important;
    padding: 8px !important;
}

/* Chatbot styling on Pearl */
.chatbot {
    background: #FAF6EE !important;
    border: 1.5px solid #C5A059 !important;
    border-radius: 14px !important;
}
.chatbot .message.user,
.chatbot [data-testid="user"],
.chatbot .user {
    background: #0F1E33 !important;
    border: 1.5px solid #C5A059 !important;
    color: #FAF6EE !important;
}
.chatbot .message.user *,
.chatbot .message.user p,
.chatbot .message.user strong,
.chatbot [data-testid="user"] *,
.chatbot [data-testid="user"] p,
.chatbot [data-testid="user"] strong,
.chatbot .user * {
    color: #FAF6EE !important;
}
.chatbot .message.bot,
.chatbot [data-testid="bot"] {
    background: #F1E8D9 !important;
    border: 1.5px solid rgba(184, 144, 67, 0.50) !important;
    color: #0F1E33 !important;
}
.chatbot .message.bot *,
.chatbot [data-testid="bot"] * {
    color: #0F1E33 !important;
}

/* Dataframe headers & cells — Champagne Gold header + bold Midnight Navy text (impossible to hide) */
.gradio-container table thead,
.gradio-container table thead tr,
.gradio-container table thead th,
.gradio-container table th,
.gradio-container .table-wrap th {
    background: #EBD9B7 !important;
    background-color: #EBD9B7 !important;
    color: #0F1E33 !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    border-bottom: 2px solid #B89043 !important;
    border-right: 1px solid rgba(184, 144, 67, 0.35) !important;
}
.gradio-container table thead th *,
.gradio-container table th *,
.gradio-container .table-wrap th * {
    color: #0F1E33 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}
.gradio-container table td {
    color: #0F1E33 !important;
    border-color: rgba(184, 144, 67, 0.30) !important;
}

footer, footer * {
    color: #4A5B70 !important;
}
"""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_header_image_data_uri() -> str:
    """Encode assets/header_bg.jpg once as a base64 data URI for reliable local & --share display."""
    if not HEADER_IMAGE_PATH.exists():
        return ""
    encoded = base64.b64encode(HEADER_IMAGE_PATH.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@lru_cache(maxsize=1)
def get_analyzer() -> ReviewSenseAnalyzer:
    """Load and cache the single best available sentiment model automatically."""
    return ReviewSenseAnalyzer(
        backend=get_default_best_backend(),
        aspect_threshold=FIXED_ASPECT_THRESHOLD,
    )


def _format_sentiment_pill(sentiment: str, text: str | None = None) -> str:
    color, bg, border, symbol = SENTIMENT_STYLE.get(
        sentiment.lower(),
        ("#0F1E33", "#EFE6D6", "#9A8B76", "•"),
    )
    label = html.escape(text or sentiment.capitalize())
    return (
        f'<span class="rs-pill" style="color:{color} !important;background:{bg} !important;'
        f'border:1.5px solid {border} !important;">{symbol} {label}</span>'
    )


def _build_luxury_header_html(active_model_label: str) -> str:
    bg_uri = _load_header_image_data_uri()
    bg_style = (
        f"background-image: url('{bg_uri}');"
        if bg_uri
        else "background: linear-gradient(135deg, #0F1E33 0%, #1D3352 100%);"
    )
    return f"""
    <div class="rs-luxury-header" style="{bg_style}">
        <div class="rs-luxury-header-overlay"></div>
        <div class="rs-luxury-header-frame"></div>
        <div class="rs-luxury-header-content">
            <div class="rs-ornament">
                <div class="rs-ornament-line"></div>
                <div class="rs-ornament-star" style="color:#F4E5C2 !important;">✦</div>
                <div class="rs-ornament-line"></div>
            </div>
            <div class="rs-header-eyebrow" style="color:#F4E5C2 !important;">
                Bilingual Culinary Intelligence · NLP Portal
            </div>
            <h1 class="rs-header-title" style="color:#FAF6EE !important;">REVIEWSENSE AI</h1>
            <div class="rs-header-sub" style="color:#F1E8D9 !important;">
                English &amp; Bahasa Melayu Restaurant Review Analysis
            </div>
            <div class="rs-header-badge" style="color:#FAF6EE !important;background:#0F1E33 !important;border:1.5px solid #E8CFA0 !important;">
                ✦ Active Engine · {html.escape(active_model_label)}
            </div>
        </div>
    </div>
    """


def _build_home_overview_html(eda: dict[str, Any], metrics: dict[str, Any]) -> str:
    total = int(eda.get("total_preprocessed_rows", 26025))
    by_lang = eda.get("by_language", {})
    slang = int(eda.get("cleaning_impact", {}).get("slang_tokens_normalized", 7212))
    winner = metrics.get("best_sentiment_model", "xlm_roberta")
    win_stats = metrics.get("sentiment_models", {}).get(winner, {})
    best_acc = win_stats.get("accuracy", 0.7643) * 100.0
    best_f1 = win_stats.get("macro_f1", 0.7486)

    return f"""
    <div class="rs-editorial-intro">
        <div class="rs-pill-row rs-pill-row-center">
            <div class="rs-pill rs-pill-navy">✦ English · Bahasa Melayu</div>
            <div class="rs-pill rs-pill-gold">Food · Service · Price · Ambience</div>
            <div class="rs-pill rs-pill-ivory">Hospitality Sentiment AI</div>
        </div>
        <h2>Transforming Dining Feedback into Refined Intelligence</h2>
        <p>
            ReviewSense AI decodes English and Bahasa Melayu restaurant reviews into structured
            <strong>overall sentiment polarity</strong> and <strong>aspect-level dining insights</strong>—powered
            by five verified datasets and four benchmarked NLP models.
        </p>
    </div>
    <div class="rs-grid-3">
        <div class="rs-stat">
            <div class="rs-stat-label">Verified Bilingual Corpus</div>
            <div class="rs-stat-value">{total:,}</div>
            <div class="rs-stat-sub">{by_lang.get('en', 15569):,} EN · {by_lang.get('ms', 9428):,} BM · {by_lang.get('mixed', 1028):,} Mixed</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Flagship Test Accuracy</div>
            <div class="rs-stat-value">{best_acc:.1f}%</div>
            <div class="rs-stat-sub">{BACKEND_SHORT_NAMES.get(winner, winner)} · Macro-F1 {best_f1:.4f}</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Expressions Standardized</div>
            <div class="rs-stat-value">{slang:,}</div>
            <div class="rs-stat-sub">Informal &amp; colloquial tokens cleaned automatically</div>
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
                f'<div class="rs-aspect-quote">“{html.escape(clause_snip)}”</div>'
                if clause_snip
                else ""
            )
            conf_html = (
                f'<div class="rs-stat-sub" style="margin-top:6px;font-size:0.76rem;">'
                f'Confidence · {(d.sentiment_confidence or 0.0) * 100:.0f}%</div>'
            )
        else:
            pill = '<div class="rs-pill rs-pill-muted">Not mentioned</div>'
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
    for key, label, gradient in (
        ("positive", "Positive", "linear-gradient(90deg, #B3893A 0%, #D4AF6A 100%)"),
        ("neutral", "Neutral", "linear-gradient(90deg, #9C8E7A 0%, #C2B5A0 100%)"),
        ("negative", "Negative", "linear-gradient(90deg, #0F1E33 0%, #2B4568 100%)"),
    ):
        pct = float(probs.get(key, 0.0)) * 100.0
        bar_rows_html.append(
            f"""
            <div class="rs-bar-row">
                <div style="color:#0F1E33;font-weight:600;">{label}</div>
                <div class="rs-bar-track">
                    <div class="rs-bar-fill" style="width:{pct:.1f}%;background:{gradient};"></div>
                </div>
                <div style="text-align:right;color:#0F1E33;font-variant-numeric:tabular-nums;font-weight:700;">{pct:.1f}%</div>
            </div>
            """
        )

    clean_explanation = html.escape(explanation).replace("**", "")
    return f"""
    <div class="rs-card">
        <div class="rs-pill-row" style="justify-content:space-between;margin-bottom:14px;">
            <div class="rs-pill-row">
                <div style="font-family:'Cormorant Garamond',serif;font-size:1.45rem;font-weight:700;color:#0F1E33;">
                    Sentiment Verdict
                </div>
                {_format_sentiment_pill(sentiment, f"Overall: {sentiment.capitalize()} · {confidence * 100:.1f}%")}
            </div>
            <div class="rs-pill-row">
                <div class="rs-pill rs-pill-ivory">{html.escape(lang_label)}</div>
                <div class="rs-pill rs-pill-gold">{html.escape(model_label)}</div>
            </div>
        </div>

        <div class="rs-section-title">Aspect-Level Sentiment</div>
        <div class="rs-grid-4">
            {''.join(aspect_cards_html)}
        </div>

        <div class="rs-section-title">Confidence Distribution</div>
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
            <div class="rs-stat-value">{summary['positive_pct']:.1f}%</div>
            <div class="rs-stat-sub">{summary['positive_count']:,} positive · {summary['negative_count']:,} negative</div>
        </div>
        <div class="rs-stat">
            <div class="rs-stat-label">Top Complaint Aspect</div>
            <div class="rs-stat-value" style="font-size:1.6rem;">{html.escape(summary['top_complained_aspect'].replace('Ambiance', 'Ambience'))}</div>
            <div class="rs-stat-sub">Most praised: {html.escape(summary['top_praised_aspect'].replace('Ambiance', 'Ambience'))}</div>
        </div>
    </div>
    """


def build_model_comparison_figure(metrics: dict[str, Any]) -> plt.Figure:
    """Create a crisp grouped bar chart in Blue, Green, Orange, and Red on Pearl."""
    sm = metrics.get("sentiment_models", {})
    ordered = [
        ("xlm_roberta", "XLM-RoBERTa"),
        ("tfidf_logreg", "Logistic Reg."),
        ("tfidf_svm", "LinearSVC"),
        ("distilmbert", "DistilmBERT"),
    ]
    labels, accs, f1s, en_f1s, ms_f1s = [], [], [], [], []
    for k, name in ordered:
        if k not in sm:
            continue
        labels.append(name)
        accs.append(sm[k]["accuracy"] * 100.0)
        f1s.append(sm[k]["macro_f1"] * 100.0)
        en_f1s.append(sm[k].get("per_language", {}).get("en", {}).get("macro_f1", 0.0) * 100.0)
        ms_f1s.append(sm[k].get("per_language", {}).get("ms", {}).get("macro_f1", 0.0) * 100.0)

    fig, ax = plt.subplots(figsize=(7.0, 4.1), dpi=130)
    fig.patch.set_facecolor("#FAF6EE")
    ax.set_facecolor("#FAF6EE")

    x = np.arange(len(labels))
    w = 0.19
    # Vibrant Blue, Green, Orange, Red with clean dark outlines
    ax.bar(x - 1.5 * w, accs, width=w, label="Accuracy", color="#2B8FD6", edgecolor="#0F1E33", linewidth=1.0)
    ax.bar(x - 0.5 * w, f1s, width=w, label="Macro-F1", color="#48B84E", edgecolor="#0F1E33", linewidth=1.0)
    ax.bar(x + 0.5 * w, en_f1s, width=w, label="English F1", color="#F27D16", edgecolor="#0F1E33", linewidth=1.0)
    ax.bar(x + 1.5 * w, ms_f1s, width=w, label="BM Macro-F1", color="#E5394E", edgecolor="#0F1E33", linewidth=1.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#0F1E33", fontsize=9.5, fontweight="bold")
    ax.set_ylim(50, 86)
    ax.set_ylabel("Score (%)", color="#0F1E33", fontsize=9.5, fontweight="bold")
    ax.set_title(
        "Test-Set Performance Comparison (All 4 Models)",
        color="#0F1E33",
        fontsize=11.5,
        fontweight="bold",
        pad=26,
    )
    ax.tick_params(axis="y", colors="#0F1E33", labelsize=8.5)
    ax.grid(axis="y", color="#D8CCB8", linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#0F1E33")
        ax.spines[spine].set_linewidth(1.1)

    # Place legend cleanly above plot area (zero overlap with bars or title)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=True,
        facecolor="#F1E8D9",
        edgecolor="#C5A059",
        labelcolor="#0F1E33",
        fontsize=8.2,
    )
    fig.tight_layout()
    return fig


def build_confusion_matrix_figure(metrics: dict[str, Any]) -> plt.Figure:
    """Create a vibrant Blue -> Green -> Orange -> Red confusion matrix heatmap."""
    sm = metrics.get("sentiment_models", {})
    winner = metrics.get("best_sentiment_model", "xlm_roberta")
    cm = np.array(sm.get(winner, {}).get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
    classes = ["Negative", "Neutral", "Positive"]

    # Crisp 4-hue Blue -> Green -> Orange -> Red colormap tuned for vivid non-muddy stops
    vibrant_cmap = LinearSegmentedColormap.from_list(
        "blue_green_orange_red",
        [
            (0.00, "#D6EEFC"),
            (0.16, "#2B8FD6"),
            (0.43, "#3EB650"),
            (0.65, "#F27D16"),
            (1.00, "#E5394E"),
        ],
    )

    fig, ax = plt.subplots(figsize=(5.1, 4.1), dpi=130)
    fig.patch.set_facecolor("#FAF6EE")
    ax.set_facecolor("#FAF6EE")

    im = ax.imshow(cm, cmap=vibrant_cmap, aspect="equal")
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(classes, color="#0F1E33", fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(classes, color="#0F1E33", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Predicted Label", color="#0F1E33", fontsize=9.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Label", color="#0F1E33", fontsize=9.5, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Confusion Matrix — {BACKEND_SHORT_NAMES.get(winner, winner)}",
        color="#0F1E33",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )

    # Crisp cell borders between squares
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color="#0F1E33", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)

    vmin, vmax = float(cm.min()), float(cm.max())
    span = max(1.0, vmax - vmin)
    for i in range(3):
        for j in range(3):
            val = int(cm[i, j])
            norm_v = (val - vmin) / span
            # High-contrast bold text: dark navy on pale blue cells, pure white on rich saturated cells
            txt_color = "#FFFFFF" if norm_v >= 0.22 else "#0F1E33"
            ax.text(
                j,
                i,
                f"{val:,}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=11,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_color("#0F1E33")
        spine.set_linewidth(1.4)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
    cbar.ax.yaxis.set_tick_params(color="#0F1E33", labelcolor="#0F1E33", labelsize=8.5)
    cbar.outline.set_edgecolor("#0F1E33")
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
            {"Dataset Source": "Malaysia Google Maps Reviews", "Language": "English / Bahasa Melayu", "Reviews": "9,066"},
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
    """Construct and return the Pearl Regal Heritage ReviewSense AI Gradio app."""
    eda = _load_json(EDA_SUMMARY_PATH)
    metrics = _load_json(MODEL_METRICS_PATH)
    active_backend = get_default_best_backend()
    active_model_label = BACKEND_SHORT_NAMES.get(active_backend, active_backend)
    demo_df = build_sample_demo_dataframe()

    with gr.Blocks(title="ReviewSense AI — Bilingual Restaurant Review NLP") as demo:
        last_live_state = gr.State(value=None)
        last_batch_state = gr.State(value=None)

        # Grand Centered Luxury Header with User's Restaurant Photograph
        gr.HTML(_build_luxury_header_html(active_model_label))

        with gr.Tabs(selected="home", elem_id="main_tabs") as main_tabs:
            # -----------------------------------------------------------------
            # 1. HOME
            # -----------------------------------------------------------------
            with gr.Tab("Home", id="home"):
                gr.HTML(_build_home_overview_html(eda, metrics))

                with gr.Row():
                    home_go_live = gr.Button("Analyze a Review", variant="primary", size="lg")
                    home_go_chat = gr.Button("Ask AI Assistant", size="lg")
                    home_go_about = gr.Button("About & Models", size="lg")

                gr.HTML(
                    """
                    <div class="rs-grid-3" style="margin-top:20px;">
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">I.</div>
                            <div class="rs-pillar-title">Review Analyzer</div>
                            <div class="rs-pillar-body">
                                Analyze individual reviews or upload CSV files for instant overall polarity,
                                language detection, and clause-level Food, Service, Price, and Ambience scores.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">II.</div>
                            <div class="rs-pillar-title">AI Assistant</div>
                            <div class="rs-pillar-body">
                                Ask common questions about ReviewSense AI, model accuracy, and datasets—or
                                type <code>navigate</code> or <code>redirect</code> to jump straight to any section.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">III.</div>
                            <div class="rs-pillar-title">About &amp; Models</div>
                            <div class="rs-pillar-body">
                                Explore how ReviewSense AI works, our five verified datasets, four-model
                                benchmark comparison, and visual evaluation charts.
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
                            "Enter any restaurant review in **English** or **Bahasa Melayu**. "
                            "Language detection and sentiment analysis run automatically."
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
                            value='<div class="rs-card" style="color:#3B4C63;text-align:center;">Click <strong>Analyze Review</strong> to inspect overall sentiment and aspect-level opinions.</div>'
                        )

                    # 2B. Batch CSV
                    with gr.Tab("Batch CSV", id="batch"):
                        gr.Markdown(
                            "Upload a UTF-8 `.csv` file containing a review text column "
                            "(e.g., `review_text`, `text`, `review`, or `comment`) — or run our 10-review bilingual sample."
                        )
                        with gr.Row():
                            csv_upload = gr.File(
                                label="Upload CSV File",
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
                    "Ask any question about **ReviewSense AI**, datasets, or model performance — "
                    "type **`Analyze: <review>`** to evaluate a review in chat, or type "
                    "**`navigate to <page>`** / **`redirect to <page>`** (e.g., *navigate to Live Analyzer*) to jump straight to a section."
                )

                chatbot = gr.Chatbot(
                    label="ReviewSense AI Concierge",
                    value=[
                        {
                            "role": "assistant",
                            "content": (
                                "Welcome to **ReviewSense AI**. "
                                "Ask any of the 10 common questions below or type your own—and type "
                                "**`navigate to ...`** or **`redirect to ...`** whenever you want me to open another page for you."
                            ),
                        }
                    ],
                    height=370,
                )

                with gr.Row():
                    chat_input = gr.Textbox(
                        label="Ask a question",
                        placeholder="Ask about ReviewSense AI, type 'Analyze: ...', or 'navigate to Live Analyzer'",
                        scale=5,
                        show_label=False,
                    )
                    chat_send_btn = gr.Button("Send", variant="primary", scale=1)

                gr.Markdown("**Common Questions (click to ask):**")
                starter_items = list(STARTER_SUGGESTIONS.items())
                starter_btns: list[tuple[gr.Button, str]] = []
                for row_start in range(0, len(starter_items), 5):
                    with gr.Row():
                        for label, full_q in starter_items[row_start : row_start + 5]:
                            btn = gr.Button(label, size="sm")
                            starter_btns.append((btn, full_q))

                clear_chat_btn = gr.Button("Clear Conversation", size="sm", variant="secondary")

            # -----------------------------------------------------------------
            # 4. ABOUT & MODELS
            # -----------------------------------------------------------------
            with gr.Tab("About & Models", id="about"):
                gr.HTML(
                    """
                    <div class="rs-card">
                        <div class="rs-section-title" style="margin-top:0;">Platform Overview</div>
                        <h3 style="margin:4px 0 10px 0;">About ReviewSense AI</h3>
                        <p style="color:#1E324B;line-height:1.72;margin-bottom:0;">
                            <strong>ReviewSense AI</strong> is an intelligent bilingual restaurant review analysis
                            platform built for hospitality brands, cafés, and food businesses. It automatically
                            analyzes customer feedback in <strong>English</strong> and <strong>Bahasa Melayu</strong>,
                            transforming unstructured dining reviews into clear overall sentiment
                            (<em>Positive, Neutral, or Negative</em>) and actionable aspect-level ratings across
                            <strong>Food, Service, Price, and Ambience</strong>.
                        </p>
                    </div>
                    <div class="rs-grid-3">
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">I.</div>
                            <div class="rs-pillar-title">Smart Bilingual Understanding</div>
                            <div class="rs-pillar-body">
                                Automatically identifies English and Bahasa Melayu reviews, cleans noisy text,
                                standardizes everyday dining expressions, and preserves critical negation words
                                so customer intent is never misunderstood.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">II.</div>
                            <div class="rs-pillar-title">Multi-Model Sentiment Intelligence</div>
                            <div class="rs-pillar-body">
                                Powered by a fine-tuned multilingual Transformer (<strong>XLM-RoBERTa</strong>)
                                benchmarked alongside fast classical machine learning models
                                (<strong>Logistic Regression</strong>, <strong>LinearSVC</strong>, and
                                <strong>DistilmBERT</strong>) for dependable polarity scoring.
                            </div>
                        </div>
                        <div class="rs-card" style="margin-bottom:0;">
                            <div class="rs-pillar-num">III.</div>
                            <div class="rs-pillar-title">Aspect-Level Opinion Breakdown</div>
                            <div class="rs-pillar-body">
                                Evaluates mixed customer feedback clause by clause across
                                <strong>Food, Service, Price, and Ambience</strong>, helping operators pinpoint
                                standout dishes and service gaps from single reviews or bulk CSV files.
                            </div>
                        </div>
                    </div>
                    """
                )

                gr.Markdown("### 5 Open Datasets (26,025 Deduplicated Reviews)")
                gr.Dataframe(value=_build_datasets_dataframe(), interactive=False, show_label=False)

                gr.Markdown("### Model Performance Benchmark (3,904 Held-Out Test Reviews)")
                gr.Dataframe(value=_build_models_dataframe(metrics), interactive=False, show_label=False)

                gr.Markdown("### Visual Model Evaluation")
                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Plot(
                            value=build_model_comparison_figure(metrics),
                            show_label=False,
                        )
                    with gr.Column(scale=2):
                        gr.Plot(
                            value=build_confusion_matrix_figure(metrics),
                            show_label=False,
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

        home_go_live.click(_go_live, outputs=[main_tabs, analyzer_tabs])
        home_go_chat.click(_go_chat, outputs=[main_tabs, analyzer_tabs])
        home_go_about.click(_go_about, outputs=[main_tabs, analyzer_tabs])

        for btn, (_, sample_text) in zip(sample_btns, QUICK_SAMPLES):
            btn.click(lambda t=sample_text: t, outputs=[review_input])

        def _run_live(text: str):
            clean = (text or "").strip()
            if not clean:
                return (
                    '<div class="rs-card" style="color:#8C6A24;text-align:center;font-weight:600;">Please enter a restaurant review or click one of the sample buttons above.</div>',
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
                '<div class="rs-card" style="color:#3B4C63;text-align:center;">Cleared. Enter a review and click <strong>Analyze Review</strong>.</div>',
            ),
            outputs=[review_input, live_output_html],
        )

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
                    '<div class="rs-card" style="color:#8C6A24;text-align:center;font-weight:600;">Please upload a `.csv` file first, or click <strong>Run 10-Review Demo CSV</strong>.</div>',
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

        def _chat_respond(
            user_text: str,
            history: list[dict[str, Any]],
            live_payload: dict[str, Any] | None,
            batch_payload: dict[str, Any] | None,
        ):
            prompt = (user_text or "").strip()
            if not prompt:
                return history, "", gr.skip(), gr.skip()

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

            new_history = list(history or [])
            new_history.append({"role": "user", "content": prompt})
            new_history.append({"role": "assistant", "content": reply.answer_markdown})

            # Navigate ONLY when the user explicitly used 'navigate' or 'redirect'
            if reply.navigate_to in ("home", "live", "batch", "about"):
                main_upd, sub_upd = _resolve_target_tabs(reply.navigate_to)
                return new_history, "", main_upd, sub_upd

            return new_history, "", gr.skip(), gr.skip()

        chat_send_btn.click(
            _chat_respond,
            inputs=[chat_input, chatbot, last_live_state, last_batch_state],
            outputs=[chatbot, chat_input, main_tabs, analyzer_tabs],
        )
        chat_input.submit(
            _chat_respond,
            inputs=[chat_input, chatbot, last_live_state, last_batch_state],
            outputs=[chatbot, chat_input, main_tabs, analyzer_tabs],
        )

        for btn, full_q in starter_btns:
            btn.click(
                lambda h, lp, bp, q=full_q: _chat_respond(q, h, lp, bp),
                inputs=[chatbot, last_live_state, last_batch_state],
                outputs=[chatbot, chat_input, main_tabs, analyzer_tabs],
            )

        clear_chat_btn.click(
            lambda: [
                {
                    "role": "assistant",
                    "content": "Conversation cleared. Ask any question about **ReviewSense AI** or choose a common question below.",
                }
            ],
            outputs=[chatbot],
        )

    return demo


def launch_gradio(share: bool = False, server_port: int = 7860) -> None:
    """Launch the ReviewSense AI Pearl Regal Heritage Gradio portal."""
    demo = build_gradio_app()
    theme = gr.themes.Base(
        primary_hue="amber",
        secondary_hue="stone",
        neutral_hue="stone",
    )
    demo.launch(
        theme=theme,
        css=CUSTOM_CSS,
        head=LUXURY_HEAD_HTML,
        server_port=server_port,
        share=share,
        inbrowser=True,
    )
