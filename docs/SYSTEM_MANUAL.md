# ReviewSense AI — System Manual

**Course:** BAXI 3413 — Natural Language Processing (Semester 1, Session 2026/2027)  
**Institution:** Faculty of Artificial Intelligence and Cyber Security, Universiti Teknikal Malaysia Melaka (UTeM)  
**Application:** ReviewSense AI `v1.0.0` — Bilingual (English, Bahasa Melayu & Malaysian Manglish) Restaurant Review Sentiment & Aspect Analysis Portal  
**Interface Framework:** Gradio (`gr.Blocks`)

---

## 1. System Overview

**ReviewSense AI** is an end-to-end Natural Language Processing (NLP) web portal that analyzes restaurant reviews written in **English (`en`)**, **Bahasa Melayu (`ms`)**, and **Malaysian Manglish / code-switched text (`mixed`)**.

The portal is organized into **4 streamlined sections**:
1. **Home** — Project introduction, verified corpus/model statistics, and quick navigation buttons.
2. **Review Analyzer** *(2 inner tabs)*:
   - **Live Analyzer** — Single-review sentiment classification (`Positive`, `Neutral`, `Negative`), automatic language detection, clause-level aspect sentiment (`Food`, `Service`, `Price`, `Ambience`), probability bars, and a plain-language explanation.
   - **Batch CSV** — Upload a UTF-8 `.csv` review file (or run the built-in 10-review bilingual demo), view summary KPIs and results table, and download the annotated CSV.
3. **AI Assistant (Chatbot)** — Grounded conversational guide handling **9 common project/portal queries**, inline review testing (`Analyze: <review>`), and working redirect buttons that jump straight to the relevant tab.
4. **About & Models** — System overview, BAXI 3413 NLP techniques (Text Pre-Processing, TF-IDF Feature Engineering, Text Classification, Neural Language Models, Discourse Analysis), 5 open dataset sources (`26,025` deduplicated reviews), 4-model benchmark comparison chart/table, winning model confusion matrix (`XLM-RoBERTa`), and strengths/limitations.

---

## 2. System Requirements

### Hardware Requirements

| Component | Minimum (CPU Mode — TF-IDF Models) | Recommended (GPU Mode — All 4 Models incl. XLM-RoBERTa) |
| --- | --- | --- |
| **Processor** | Dual-core CPU (Intel i3 / Ryzen 3 or newer) | Quad-core CPU or better |
| **RAM** | 4 GB | 8 GB or higher |
| **GPU** | Not required | NVIDIA GPU with ≥ 4 GB VRAM (tested on RTX 2050) |
| **Disk Space** | ~500 MB | ~4.5 GB (includes Transformer model weights & PyTorch CUDA) |
| **Internet** | Optional (required only for initial install or `--share` demo link) | Optional |

### Software Requirements
- **Operating System:** Windows 10/11 (primary tested environment), macOS, or Linux
- **Python:** Version **3.11 – 3.13** (`3.13.5` used during development)
- **Web Browser:** Any modern browser (Google Chrome, Microsoft Edge, Firefox, Safari)
- **Package Manager:** `pip` (bundled with Python)

### Key Python Dependencies
- **Standard / CPU Install (`requirements.txt`):** `gradio>=5.0.0`, `pandas`, `requests`, `scikit-learn`, `joblib`, `matplotlib`
- **Full GPU Install (`requirements-local-gpu.txt`):** Adds `torch==2.11.0+cu128`, `transformers`, and `pyarrow` for fine-tuning and running `XLM-RoBERTa` and `DistilmBERT` locally.

---

## 3. Project Folder Structure

```text
ReviewSense-AI/
├── app.py                        # Main Gradio portal entry point (--check / --share / --port)
├── requirements.txt              # Standard CPU + Gradio dependencies
├── requirements-local-gpu.txt    # Full CUDA 12.8 GPU + Transformer dependencies
├── README.md                     # Project overview & quickstart
├── config/
│   └── settings.py               # Centralized labels, paths, and model constants
├── data/
│   ├── raw/                      # Original downloaded datasets (excluded from Git)
│   └── processed/
│       ├── reviews_preprocessed.csv   # 26,025 cleaned bilingual reviews
│       └── eda_summary.json           # Verified dataset & cleaning statistics
├── saved_models/
│   ├── tfidf_logreg_sentiment.joblib  # Classical ML baseline (70.49% acc)
│   ├── tfidf_svm_sentiment.joblib     # Classical ML baseline (70.24% acc)
│   ├── tfidf_logreg_aspects.joblib    # Multi-label 4-aspect detector
│   ├── evaluation_metrics.json        # Verified 3,904-row test evaluation metrics
│   ├── xlmr_sentiment/                # 12-layer XLM-RoBERTa weights (~1.05 GB, optional/local)
│   └── distilmbert_sentiment/         # 6-layer DistilmBERT weights (~519 MB, optional/local)
├── src/
│   ├── data/                     # Dataset loading, validation, aspect tagging
│   ├── preprocessing/            # Cleaning, Malay/Gen-Z slang normalization, language ID
│   ├── models/                   # Classical ML, Transformer training/inference, evaluation
│   ├── nlp/                      # Unified analyzer, discourse aspect sentiment, chatbot engine
│   └── ui/
│       ├── gradio_ui.py          # 4-section dark-themed Gradio portal & charts
│       └── batch.py              # Batch CSV inference & KPI summarization
├── scripts/
│   ├── build_dataset.py          # Rebuild unified 5-source dataset
│   ├── preprocess_dataset.py     # Clean, normalize & run EDA
│   └── train_and_evaluate.py     # Train & evaluate all models
├── docs/
│   ├── SYSTEM_MANUAL.md          # This setup & user manual
│   ├── MODEL_EVALUATION.md       # Full benchmark report
│   ├── EDA_REPORT.md             # Exploratory Data Analysis report
│   └── PROJECT_SPEC.md           # Project specification & schema
└── tests/
    ├── test_setup.py             # Entry-point & package smoke tests
    ├── test_dataset_stage1.py    # Schema, tagging & leakage tests
    ├── test_preprocessing_stage2.py   # Slang, negation & language ID tests
    ├── test_models_stage3.py     # Model artifact & inference tests
    └── test_dashboard_stage4.py  # Gradio build, batch & chatbot tests
```

---

## 4. Installation & Setup Guide

### Step 1: Obtain the Project Source Code
- **From GitHub:**
  ```powershell
  git clone https://github.com/ZutraAsterisk7/Review-Sense-AI-Powered.git
  cd Review-Sense-AI-Powered
  ```
- **Or from the submitted ZIP:** Extract the ZIP archive and open **PowerShell** (or **Command Prompt**) inside the `ReviewSense-AI` folder.

### Step 2: Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Python Libraries

- **Option A — Standard / Fast CPU Setup (Recommended for any laptop without an NVIDIA GPU):**
  ```powershell
  pip install -r requirements.txt
  ```
  *(Runs `TF-IDF + Logistic Regression` at `70.49%` test accuracy automatically with zero GPU needed.)*

- **Option B — Full GPU Setup (Recommended if you have an NVIDIA GPU and the Transformer folders):**
  ```powershell
  pip install -r requirements-local-gpu.txt
  ```
  *(Enables the flagship `12-layer XLM-RoBERTa` at `76.43%` test accuracy and `DistilmBERT`.)*

### Step 4: Optional — Add Transformer Model Folders
Because GitHub rejects single files larger than 100 MB, the two large Transformer weight folders are distributed separately via Google Drive (if provided by the group). To enable **XLM-RoBERTa** and **DistilmBERT** locally, extract them into:
- `saved_models/xlmr_sentiment/`
- `saved_models/distilmbert_sentiment/`

If these folders are absent, **ReviewSense AI automatically falls back** to `tfidf_logreg` with no code changes or errors.

### Step 5: Verify the Installation
Run the built-in health check:
```powershell
.\.venv\Scripts\python.exe app.py --check
```
Expected output ends with:
```text
Stage 4 Web Portal  : Ready (Gradio — launch with `python app.py`)
Status: All ReviewSense AI modules verified and ready.
```

---

## 5. Running the System

### Local Mode (Standard)
```powershell
cd C:\Projects\ReviewSense-AI
.\.venv\Scripts\python.exe app.py
```
Your default browser will open automatically at **`http://127.0.0.1:7860`**.

### Public Presentation Mode (Free 72-Hour Share Link)
```powershell
.\.venv\Scripts\python.exe app.py --share
```
Gradio prints a temporary public URL such as `https://xxxxxxxx.gradio.live` that anyone (including lecturers on their own devices) can open while your laptop stays on.

### Custom Port
```powershell
.\.venv\Scripts\python.exe app.py --port 7861
```

### Stopping the Server
Click inside the terminal window running the app and press **`Ctrl + C`**.

---

## 6. User Guide (Portal Sections)

### 1. Home
- Displays the product overview, verified corpus size (**26,025 reviews**), winning test accuracy (**76.4%** with `XLM-RoBERTa`), and standardized slang token count (**7,212 tokens**).
- Click **Analyze a Review**, **Ask AI Assistant**, or **About & Models** to jump directly to any section.

### 2. Review Analyzer
Contains two inner tabs:
- **Live Analyzer:**
  1. Click one of the 5 quick sample buttons (`English`, `Bahasa Melayu`, `Malay SMS Slang`, `Malaysian Manglish`, `Gen-Z Malay Slang`) **or** type any restaurant review.
  2. Click **Analyze Review**.
  3. View the **overall sentiment badge**, **confidence %**, **detected language**, **4 aspect cards** (`Food`, `Service`, `Price`, `Ambience`) with quoted evidence clauses, **sentiment probability bars**, and a concise **plain-language explanation**.
- **Batch CSV:**
  1. Click **Run 10-Review Demo CSV** for an instant demonstration, **or** upload any UTF-8 `.csv` containing a text column (e.g., `review_text`, `text`, `review`, or `comment`) and click **Analyze Uploaded CSV**.
  2. Review the summary KPIs (**Reviews Processed**, **Positive Share**, **Top Complaint Aspect**) and full results table.
  3. Click the generated file under **Download Analyzed CSV** to export predictions.

### 3. AI Assistant (Chatbot)
- Click any of the **9 common question buttons** or type your own question (e.g., model accuracy, datasets, Malay slang handling, CSV format, limitations, or session review summary).
- Type **`Analyze: <your review>`** to run the live NLP model directly inside the chat window.
- Click any **Go to ...** redirect button below the chat (`Home`, `Live Analyzer`, `Batch CSV`, `About & Models`) to jump straight to that tab.
- The assistant is strictly **evidence-grounded**—if no review or CSV has been analyzed yet, it reports that clearly instead of fabricating insights.

### 4. About & Models
- Summarizes the BAXI 3413 NLP techniques implemented (*Text Pre-Processing*, *TF-IDF Feature Engineering*, *Text Classification*, *Neural Language Models*, and *Discourse Analysis*).
- Lists all **5 open datasets** (`26,025` deduplicated reviews, zero cross-split leakage).
- Shows the **4-model held-out test benchmark** (`3,904` unseen reviews), a **comparison bar chart**, a **confusion matrix heatmap** for the winning model (`XLM-RoBERTa`), and **Strengths & Known Limitations**.

---

## 7. Running Automated Tests

To verify dataset integrity, bilingual preprocessing, trained models, chatbot grounding, and the Gradio UI build:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Expected result: **`Ran 32 tests ... OK`**.

---

## 8. Troubleshooting Common Issues

| Issue | Cause | Solution |
| --- | --- | --- |
| `Activate.ps1 cannot be loaded` (PowerShell) | Windows execution policy | Run `.\.venv\Scripts\python.exe app.py` directly without activating, or use Command Prompt (`.venv\Scripts\activate.bat`). |
| `Address already in use` on port `7860` | Another app instance is already running | Close the old terminal (`Ctrl + C`) or run `.\.venv\Scripts\python.exe app.py --port 7861`. |
| App uses `Logistic Regression` instead of `XLM-RoBERTa` | `saved_models/xlmr_sentiment/` or `torch` is not present | Expected automatic fallback. Place `xlmr_sentiment/` inside `saved_models/` and install `requirements-local-gpu.txt` to enable XLM-RoBERTa. |
| CSV upload shows error | Missing text column or non-UTF-8 encoding | Save the CSV as **UTF-8** and include a column named `review_text`, `text`, `review`, or `comment`. |
| Browser does not open automatically | OS browser launch restriction | Open Chrome/Edge manually and navigate to `http://127.0.0.1:7860`. |

---

## 9. Optional: Reproducing Dataset & Training Pipeline

If the full raw datasets are placed inside `data/raw/`, the pipeline can be reproduced in order:
```powershell
.\.venv\Scripts\python.exe scripts\build_dataset.py
.\.venv\Scripts\python.exe scripts\preprocess_dataset.py
.\.venv\Scripts\python.exe scripts\train_and_evaluate.py
```

---

## 10. Pre-Submission Checklist (Due: 2 January 2027, 5:00pm)

- [ ] Name the submission folder with your **Group Name**.
- [ ] Sub-folder `1) Presentation Slides/` — contains slides covering Introduction, Data Collection & Model Development, Techniques, Conclusion (Strengths/Weaknesses/Reflection), and Demo.
- [ ] Sub-folder `2) Program Code/` — contains the project source code, `requirements.txt`, and this **System Manual** ([docs/SYSTEM_MANUAL.md](file:///c:/Projects/ReviewSense-AI/docs/SYSTEM_MANUAL.md)).
- [ ] Zip the folder and upload to **ULearn / OneDrive** before **2 January 2027, 5:00pm**.
