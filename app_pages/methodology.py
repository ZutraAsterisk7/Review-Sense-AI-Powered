"""About & methodology page — System architecture, datasets, NLP design, and limitations."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_page_header
from src.ui.state import load_eda_summary, load_eval_metrics

render_page_header(
    title="About & methodology",
    subtitle=(
        "Technical documentation of ReviewSense AI's bilingual NLP pipeline, open data "
        "provenance, machine learning architectures, and research limitations."
    ),
    badge_text="System documentation",
    icon=":material/menu_book:",
)

eda = load_eda_summary()
metrics = load_eval_metrics()
impact = eda.get("cleaning_impact", {})

# 1. System Overview
with st.container(border=True):
    st.subheader("1. System overview", icon=":material/hub:")
    st.markdown(
        "**ReviewSense AI** is a bilingual Natural Language Processing (NLP) platform engineered "
        "to analyze restaurant and dining feedback in **English (`en`)**, **Bahasa Melayu (`ms`)**, "
        "and **code-switched Malaysian Manglish (`mixed`)**.\n\n"
        "Unlike single-language sentiment tools that misclassify informal Malaysian abbreviations "
        "or collapse mixed feedback into one opaque label, ReviewSense AI combines **bilingual "
        "slang normalization**, **lexical-morphological language identification**, **overall 3-class "
        "sentiment inference**, and **clause-level aspect analysis** across **Food, Service, Price, and Ambience**."
    )

    st.table(
        {
            ":material/badge: Product": "**ReviewSense AI v1.0.0** — Bilingual Restaurant Review Analysis & Consumer Insights",
            ":material/translate: Supported languages": ":blue-badge[English (en)] :violet-badge[Bahasa Melayu (ms)] :green-badge[Malaysian Manglish (mixed)]",
            ":material/neurology: Trained models": "`XLM-RoBERTa` (`12-layer`), `DistilmBERT` (`6-layer`), `TF-IDF + Logistic Regression`, `TF-IDF + Calibrated LinearSVC`, `Multi-Output Aspect Classifier`",
            ":material/terminal: Core stack": "Python 3.13 · PyTorch (CUDA FP16) · Hugging Face Transformers · scikit-learn · Streamlit · Apache ECharts",
        },
        border="horizontal",
        alt="Technical specification summary for ReviewSense AI",
    )

# 2. Pipeline Architecture Diagram
with st.container(border=True):
    st.subheader("2. End-to-end NLP architecture", icon=":material/account_tree:")
    st.mermaid_chart(
        """
        flowchart LR
            A["Raw Bilingual Review (EN / BM / Manglish)"] --> B["Stage 2 Noise & Slang Normalizer"]
            B --> C["Language Identifier (en / ms / mixed)"]
            B --> D["Dual Representation Builder"]
            D --> E["XLM-RoBERTa & DistilmBERT Transformers (Contextual Subwords)"]
            D --> F["Hybrid Word + Char-WB TF-IDF (LR / LinearSVC)"]
            E --> G["3-Class Overall Sentiment + Clause Polarity"]
            F --> H["4-Category Aspect Detector (Food, Service, Price, Ambience)"]
            G --> I["Structured Consumer Insights & CSV Export"]
            H --> I
        """,
        alt="Flowchart of ReviewSense AI from raw bilingual review through normalization, dual models, and structured aspect insights",
    )

# 3. Bilingual NLP Techniques & Datasets
col_nlp, col_data = st.columns(2)
with col_nlp.container(border=True, height="stretch"):
    st.subheader("3. Bilingual NLP techniques", icon=":material/auto_fix_high:")
    st.markdown(
        f"- **Structural noise removal**: Unescapes HTML entities and strips URLs "
        f"(`{impact.get('urls_cleaned', 1412):,}` rows) and `@mentions` (`{impact.get('mentions_cleaned', 981):,}` rows) "
        "so classifiers never overfit to social link tokens.\n"
        f"- **Malay reduplication & elongation handling**: Expands numeral-`2` reduplications "
        f"(`sedap2` → `sedap-sedap`, `{impact.get('malay_redup2_expanded', 219):,}` rows) and compresses expressive character stretching "
        f"(`lambattt` → `lambat`, `foood` → `food`, `{impact.get('elongated_words_normalized', 372):,}` rows).\n"
        f"- **Negation-safe slang normalization**: Standardizes `{impact.get('slang_tokens_normalized', 4190):,}` Malaysian SMS/colloquial tokens "
        "(`x` / `tak` → `tidak`, `xde` → `tidak ada`, `mknn` → `makanan`, `sdp` → `sedap`, `svs` → `servis`) and English contractions (`wasn't` → `was not`) while strictly protecting negation markers.\n"
        "- **Clause-level aspect sentiment**: Segments multi-clause reviews around discourse contrast markers (`but`, `however`, `tapi`, `tetapi`, `cuma`) and evaluates each detected aspect clause through the trained sentiment model."
    )

with col_data.container(border=True, height="stretch"):
    total_rows = int(eda.get("total_preprocessed_rows", 26025))
    splits = eda.get("by_split", {"train": 18215, "val": 3906, "test": 3904})
    st.subheader("4. Datasets & provenance", icon=":material/database:")
    st.markdown(
        f"The unified **{total_rows:,}-review** corpus merges **five open datasets** under a strict leakage-free `70% / 15% / 15%` stratified split "
        f"(`{splits.get('train', 0):,}` train · `{splits.get('val', 0):,}` val · `{splits.get('test', 0):,}` test):\n\n"
        "1. **Malaysia Google Maps Restaurant Reviews** (`choonkhonng/malaysia-restaurant-review-datasets` — **9,066** regional Malaysian dining reviews in English, Bahasa Melayu, and Manglish across KL, Penang, Ipoh, JB, Melaka, PJ, Shah Alam, Kuching, Miri, and Langkawi, unwrapping raw `(Original)` Malay texts).\n"
        "2. **Malaya Multilingual Sentiments** (`tyqiangz/multilingual-sentiments`, Malay subset — **6,666** Bahasa Melayu 3-class sentiment records).\n"
        "3. **Yelp Restaurant Reviews** (`Yelp/yelp_review_full` — **4,497** balanced 3-class English dining reviews).\n"
        "4. **Malaysia TripAdvisor Restaurant Reviews** (**3,777** regional Malaysian restaurant reviews).\n"
        "5. **SemEval-2014 Restaurant ABSA** (`tomaarsen/setfit-absa-semeval-restaurants` — **2,019** English sentences with gold human-annotated aspect spans)."
    )

# 5. Model Architectures & 6. Limitations
col_arch, col_lim = st.columns(2)
with col_arch.container(border=True, height="stretch"):
    st.subheader("5. Model architectures", icon=":material/memory:")
    st.markdown(
        "- **Flagship Multilingual Transformer — 12-Layer XLM-RoBERTa**: Fine-tunes `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` (278M parameters, pre-trained on 100 languages + 198M multilingual sentiment texts) across all 5 datasets using FP16 mixed precision and frozen subword embeddings.\n"
        "- **Baseline Multilingual Transformer — 6-Layer DistilmBERT**: Preserved `distilbert-base-multilingual-cased` (135M parameters) checkpoint evaluated on the held-out test split.\n"
        "- **Classical Baseline 1 — TF-IDF + Logistic Regression**: 70,000 hybrid word `(1, 2)` + character `(3, 5)` features with class-balanced L2 Logistic Regression.\n"
        "- **Classical Baseline 2 — TF-IDF + Calibrated LinearSVC**: 70,000 hybrid TF-IDF features with Platt-calibrated `LinearSVC`.\n"
        "- **Hybrid Multi-Label Aspect Detector**: 4-output `MultiOutputClassifier(LogisticRegression)` paired with normalized bilingual restaurant lexicon evidence."
    )

with col_lim.container(border=True, height="stretch"):
    st.subheader("6. Project limitations", icon=":material/warning:")
    st.markdown(
        "- **Cross-domain Malay pretraining mix**: While Malaysia Google Maps reviews add authentic untranslated Bahasa Melayu dining feedback, open 3-class Bahasa Melayu corpora (`multilingual-sentiments`) also include broader Malaysian consumer commentary alongside restaurant posts.\n"
        "- **Implicit sarcasm & irony**: Sarcastic reviews lacking overt lexical polarity cues (e.g., ironic praise of a 1-hour wait) remain challenging for 128-token sequence classifiers.\n"
        "- **Clause attribution on complex sentences**: Clause-segmented aspect sentiment works reliably on explicit contrastive clauses (*\"food was delicious, but service was terrible\"*), whereas pronoun coreference across multiple sentences would benefit from dedicated span-level ABSA fine-tuning.\n"
        "- **Regional dialectal variation**: Unseen regional Malaysian dialects (e.g., heavy Kelantanese or Sarawakian spellings outside our normalization dictionary) rely on subword/character fallback."
    )
