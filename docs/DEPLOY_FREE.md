# Free 24/7 Deployment Guide ($0 Cost) — Streamlit Community Cloud

ReviewSense AI is configured for **100% free hosting** on **Streamlit Community Cloud** (`share.streamlit.io`).

- Your local `.venv` (with PyTorch CUDA 12.8 and all 4 models including XLM-RoBERTa) is **completely unaffected** ([requirements-local-gpu.txt](file:///c:/Projects/ReviewSense-AI/requirements-local-gpu.txt)).
- Cloud deployment uses [requirements.txt](file:///c:/Projects/ReviewSense-AI/requirements.txt) so Streamlit Community Cloud installs cleanly in seconds and runs the **TF-IDF Logistic Regression (`70.49%` accuracy)**, **TF-IDF LinearSVC (`70.24%` accuracy)**, **Aspect Detector (`0.9496` F1)**, all **26,025 reviews** in Insights, and the **full 4-model benchmark report** well within Streamlit Cloud's free ~1 GB RAM limit.

---

## Step 1: Push Your Project to a Free Public GitHub Repository

1. Create a free account at [github.com](https://github.com) and click **New repository** (e.g., `ReviewSense-AI`, set to **Public**).
2. Open PowerShell in `C:\Projects\ReviewSense-AI` and run (replace `YOUR_GITHUB_USERNAME`):

```powershell
git init
git branch -M main
git add .
git commit -m "Prepare ReviewSense AI for Streamlit Community Cloud"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/ReviewSense-AI.git
git push -u origin main
```

---

## Step 2: Deploy for Free on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with **Continue with GitHub** (no credit card required).
2. Click **Create app** -> **Yup, I have an app**.
3. Select:
   - **Repository:** `YOUR_GITHUB_USERNAME/ReviewSense-AI`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!**.

In ~1–2 minutes, your app will be live 24/7 at `https://reviewsense-ai.streamlit.app` (or your chosen subdomain).
