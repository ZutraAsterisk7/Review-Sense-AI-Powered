# ReviewSense AI

**ReviewSense AI** (`v1.0.0`) is a **Bilingual Intelligent Restaurant Review Analysis and Consumer Insights System** supporting **English (`en`)**, **Bahasa Melayu (`ms`)**, and **Malaysian Manglish / code-switched reviews (`mixed`)**.

---

## Verified Corpus & Model Highlights

- **26,025 Deduplicated Bilingual Reviews across 5 Open Datasets** (`18,215` Train · `3,906` Validation · `3,904` Held-Out Test, `0` cross-split leaks):
  1. **Malaysia Google Maps Restaurant Reviews** (`9,066` reviews across 10 Malaysian cities, preserving raw `(Original)` Bahasa Melayu & Manglish texts)
  2. **Malaya Multilingual Sentiments** (`6,666` Bahasa Melayu & Malaysian 3-class records)
  3. **Yelp Restaurant Reviews** (`4,497` balanced 3-class dining reviews)
  4. **Malaysia TripAdvisor Restaurant Reviews** (`3,777` regional Malaysian dining reviews)
  5. **SemEval-2014 Restaurant ABSA** (`2,019` gold human-annotated aspect sentences)
- **7,212 Malaysian Slang & SMS Tokens Standardized**: Handles formal Malay, SMS shorthand (`x sdp` -> `tidak sedap`, `mknn`/`mknan` -> `makanan`, `svs lmbt` -> `servis lambat`), Gen-Z dining slang (`bishe` -> `biasa`, `dorg` -> `mereka`, `padu` -> `hebat`, `ciput` -> `sedikit`, `kayangan` -> `mahal`), numeral-`2` reduplications (`sedap2` -> `sedap-sedap`), and Manglish code-switching.
- **4 Trained Sentiment Architectures Evaluated Side-by-Side (`3,904` Unseen Test Reviews)**:
  - **12-Layer XLM-RoBERTa (`xlm_roberta`, Winner)**: **76.43% Accuracy · 0.7486 Macro-F1** (`0.7576` English · `0.7222` Bahasa Melayu)
  - **70k-Feature TF-IDF + Logistic Regression (`tfidf_logreg`)**: **70.49% Accuracy · 0.6900 Macro-F1** (`0.37 ms/review`)
  - **70k-Feature TF-IDF + Calibrated LinearSVC (`tfidf_svm`)**: **70.24% Accuracy · 0.6728 Macro-F1** (`0.30 ms/review`)
  - **6-Layer DistilmBERT (`distilmbert`, Preserved Baseline)**: **67.42% Accuracy · 0.6670 Macro-F1**
- **4-Category Restaurant Aspect Detection (`Food`, `Service`, `Price`, `Ambience`)**: **0.9496 Macro-F1** across the full bilingual test set (**0.8330 Macro-F1** on gold human-annotated SemEval test sentences), plus clause-level aspect sentiment inference.

---

## 7-Section AI SaaS Portal (`streamlit run app.py`)

1. **Home** — Product overview, verified 26,025-review & 76.4%-accuracy KPIs, and quick navigation cards.
2. **Live Analyzer** — Real-time single-review analysis, sample review presets, clause-level aspect sentiment (**Food, Service, Price, Ambience**), ECharts confidence charts, plain-language explanation, and 4-model consensus comparison.
3. **Batch Analyzer** — UTF-8 CSV upload (plus 10-review built-in demo batch & downloadable CSV template), progress tracking, executive praise/complaint KPIs, and annotated CSV export.
4. **Insights Dashboard** — Interactive language & sentiment pill filters across all **26,025** reviews (or active batch CSV), aspect praise/complaint rates, and authentic consumer quotes.
5. **Model Performance** — Side-by-side 4-model benchmark (`XLM-RoBERTa`, `DistilmBERT`, `Logistic Regression`, `LinearSVC`), separate English vs. Bahasa Melayu breakdowns, and `3×3` confusion matrix heatmaps.
6. **AI Assistant** — Evidence-grounded conversational guide and active-session review Q&A (zero fabricated insights).
7. **About & Methodology** — Architecture diagram, bilingual NLP techniques, 5-dataset provenance, model formulations, and project limitations.

---

## Quick Start (Windows / PowerShell)

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch the ReviewSense AI SaaS Web Portal
streamlit run app.py

# 3. Command-line status or single-review JSON inference
python app.py
python app.py --review "The food was delicious, but the service was terrible."
python app.py --review "aku rasa mknan ni bishe je tapi service dorg padu"

# 4. Run the full automated test suite
python -m unittest discover -s tests -v
```
