# ReviewSense AI — System & Installation Manual

**Application:** ReviewSense AI `v1.0.0`  
**Purpose:** Bilingual (**English** & **Bahasa Melayu**) Restaurant Review Sentiment and Aspect Analysis Web Portal  
**Web Interface:** Gradio (`app.py`)

---

## 1. Quick Overview

**ReviewSense AI** analyzes restaurant customer reviews in **English** and **Bahasa Melayu**, returning:
- **Overall Sentiment:** `Positive`, `Neutral`, or `Negative` with confidence scores
- **Aspect-Level Opinions:** Independent ratings for **Food**, **Service**, **Price**, and **Ambience**
- **Batch CSV Processing:** Analyze spreadsheets of reviews and download annotated CSV results
- **AI Assistant (Chatbot):** Answers 10 common questions about ReviewSense AI and navigates directly to any page when asked using **`navigate`** or **`redirect`**

---

## 2. Necessary Files Checklist (Before Installing)

Make sure your `ReviewSense-AI` project folder contains these necessary files before running setup:

### A. Required Core Files (Must Be Present)

| File / Folder | Purpose | Status |
| --- | --- | --- |
| `app.py` | Main entry point that launches the Gradio web portal | **Required** |
| `requirements.txt` | List of Python packages for standard CPU installation | **Required** |
| `requirements-local-gpu.txt` | List of Python packages for NVIDIA GPU + Transformer mode | **Required for GPU** |
| `config/settings.py` | Paths, sentiment labels, and model configuration | **Required** |
| `src/` | All NLP, preprocessing, model, batch, chatbot, and Gradio UI code | **Required** |
| `assets/header_bg.jpg` | Luxury restaurant banner image displayed behind the portal header | **Required** |
| `saved_models/tfidf_logreg_sentiment.joblib` | Trained TF-IDF + Logistic Regression sentiment model (`70.49%` acc) | **Required** |
| `saved_models/tfidf_svm_sentiment.joblib` | Trained TF-IDF + Calibrated LinearSVC sentiment model (`70.24%` acc) | **Required** |
| `saved_models/tfidf_logreg_aspects.joblib` | Trained 4-aspect detector (`Food`, `Service`, `Price`, `Ambience`) | **Required** |
| `saved_models/evaluation_metrics.json` | Verified test benchmark scores & confusion matrix counts | **Required** |
| `data/processed/eda_summary.json` | Verified dataset counts displayed on Home & About pages | **Required** |
| `data/processed/reviews_preprocessed.csv` | Preprocessed bilingual corpus (`26,025` reviews) | **Required** |

### B. Optional Large Transformer Model Folders (For Flagship 76.43% Accuracy)

Because these two folders exceed GitHub's 100 MB single-file limit, they are shared separately (e.g., via Google Drive / ZIP):

| Folder | Size | Purpose |
| --- | --- | --- |
| `saved_models/xlmr_sentiment/` | `~1.05 GB` | Flagship 12-layer XLM-RoBERTa model (`76.43%` test accuracy) |
| `saved_models/distilmbert_sentiment/` | `~519 MB` | Preserved 6-layer DistilmBERT baseline (`67.42%` test accuracy) |

> **Important:** If you do **not** copy these two folders, ReviewSense AI **still works automatically** using `TF-IDF + Logistic Regression` (`70.49%` accuracy) with zero errors or configuration changes.

---

## 3. System Requirements

| Requirement | Standard Mode (Any PC / CPU) | Full Transformer Mode (Recommended GPU) |
| --- | --- | --- |
| **Operating System** | Windows 10/11, macOS, or Linux | Windows 10/11 or Linux |
| **Python Version** | **Python 3.11, 3.12, or 3.13** *(tested on 3.13.5)* | **Python 3.11 – 3.13** |
| **RAM** | 4 GB minimum | 8 GB or higher |
| **GPU** | Not needed | NVIDIA GPU with ≥ 4 GB VRAM (tested on RTX 2050) |
| **Disk Space** | ~500 MB free | ~4.5 GB free |
| **Browser** | Chrome, Edge, Firefox, or Safari | Chrome, Edge, Firefox, or Safari |

---

## 4. Easy Step-by-Step Installation Guide

### Step 1: Install Python (Skip if Already Installed)
1. Download **Python 3.11–3.13** from [python.org/downloads](https://www.python.org/downloads/).
2. On Windows, check the box **"Add python.exe to PATH"** at the bottom of the installer before clicking **Install Now**.
3. Verify Python works by opening **PowerShell** (or **Command Prompt**) and typing:
   ```powershell
   python --version
   ```

---

### Step 2: Get the Project Folder
Choose **one** method:
- **Option 1 (From ZIP):** Right-click the submitted ZIP file → **Extract All...** → note the extracted folder path (e.g., `C:\Projects\ReviewSense-AI`).
- **Option 2 (From GitHub):** Open PowerShell and run:
  ```powershell
  git clone https://github.com/ZutraAsterisk7/Review-Sense-AI-Powered.git
  cd Review-Sense-AI-Powered
  ```

---

### Step 3: Open Terminal Inside the Project Folder
In Windows PowerShell or Command Prompt, navigate into the project folder:
```powershell
cd C:\Projects\ReviewSense-AI
```
*(Replace with your actual extracted path if different.)*

---

### Step 4: Create a Virtual Environment (`.venv`)
Run this once to keep all libraries isolated and clean:
```powershell
python -m venv .venv
```

---

### Step 5: Install Required Libraries

Pick **Option A** (easiest, works on every laptop) OR **Option B** (if you have an NVIDIA GPU and the Transformer model folders):

#### Option A — Standard Setup (Easiest · ~2 Minutes · Any Laptop)
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### Option B — Full NVIDIA GPU + XLM-RoBERTa Setup
1. Extract `xlmr_sentiment` and `distilmbert_sentiment` into `saved_models/` so you have:
   - `saved_models\xlmr_sentiment\config.json` & `model.safetensors`
   - `saved_models\distilmbert_sentiment\config.json` & `model.safetensors`
2. Install GPU dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements-local-gpu.txt
   ```

*(macOS / Linux users: replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.)*

---

### Step 6: Verify Everything Is Ready
Run the built-in health check:
```powershell
.\.venv\Scripts\python.exe app.py --check
```
You should see:
```text
Stage 4 Web Portal  : Ready (Gradio — launch with `python app.py`)
Status: All ReviewSense AI modules verified and ready.
```

---

## 5. How to Run the System

### Launch Locally (Standard)
```powershell
cd C:\Projects\ReviewSense-AI
.\.venv\Scripts\python.exe app.py
```
1. Wait a few seconds for the server to start.
2. Your browser will open automatically to **`http://127.0.0.1:7860`** (open it manually in Chrome/Edge if it does not auto-open).
3. Keep the terminal window open while using the portal.

### Launch with a Free Public Share Link (Valid 72 Hours)
```powershell
.\.venv\Scripts\python.exe app.py --share
```
Gradio will display a public `https://xxxxxxxx.gradio.live` URL that anyone can open from any device.

### Use a Different Port (If `7860` Is Busy)
```powershell
.\.venv\Scripts\python.exe app.py --port 7861
```

### Stop the Application
Click inside the terminal window and press **`Ctrl + C`**.

---

## 6. How to Use the Portal

1. **Home**
   - Displays the overview of ReviewSense AI, verified dataset/accuracy cards, and quick shortcut buttons to every section.
2. **Review Analyzer**
   - **Live Analyzer:** Click any **English** or **Bahasa Melayu** sample button (or type your own review) and click **Analyze Review** to inspect overall polarity, detected language, 4 aspect cards (`Food`, `Service`, `Price`, `Ambience`), confidence bars, and explanation.
   - **Batch CSV:** Click **Run 10-Review Demo CSV** or upload any UTF-8 `.csv` with a review text column (`review_text`, `text`, `review`, `comment`, or `feedback`), click **Analyze Uploaded CSV**, inspect the table, and download the annotated `.csv`.
3. **AI Assistant**
   - Click any of the **10 Common Questions** or type your own question (keyword-matched across product overview, languages, single review analysis, aspects, Batch CSV, best model, datasets, preprocessing, navigation help, and session review summary).
   - Type **`Analyze: <your review>`** to analyze a review right inside the chat.
   - **Chat-Driven Navigation:** Include the word **`navigate`** or **`redirect`** plus a destination to switch tabs automatically:
     - `navigate to Home`
     - `navigate to Live Analyzer`
     - `redirect to Batch CSV`
     - `redirect to About & Models`
4. **About & Models**
   - Presents the platform overview, 3 core system capabilities, the 5 open datasets table (`26,025` reviews), the 4-model benchmark table (`3,904` held-out test reviews), the **Model Performance Comparison** bar chart, and the **Confusion Matrix** for the winning model (`XLM-RoBERTa`).

---

## 7. Running Automated Tests (Optional)

To verify all modules, models, preprocessing, chatbot logic, and the Gradio UI:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 8. Troubleshooting

| Problem | Simple Fix |
| --- | --- |
| `'python' is not recognized` | Re-run the Python installer and check **"Add python.exe to PATH"**, then open a new PowerShell window. |
| PowerShell blocks `Activate.ps1` | Skip activation completely and run commands directly with `.\.venv\Scripts\python.exe ...` as shown above. |
| `Address already in use` on port `7860` | Stop the old terminal (`Ctrl + C`) or run `.\.venv\Scripts\python.exe app.py --port 7861`. |
| Header banner photo does not appear | Confirm `assets\header_bg.jpg` exists inside your `ReviewSense-AI` folder and refresh (`Ctrl + F5`). |
| Active engine shows `Logistic Regression` instead of `XLM-RoBERTa` | Normal CPU fallback when `saved_models\xlmr_sentiment\` or `torch` is not installed. Follow **Option B** in Step 5 to enable XLM-RoBERTa. |
| CSV upload fails | Ensure the file is saved as **UTF-8 CSV** and contains at least one text column (`review_text`, `text`, `review`, or `comment`). |
