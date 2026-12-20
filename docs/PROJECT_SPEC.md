# ReviewSense AI — Stage 1 Specification & Unified Dataset Design

## 1. Project Scope & Target NLP Tasks

**ReviewSense AI** analyzes bilingual restaurant reviews written in **English (`en`)**, **Bahasa Melayu (`ms`)**, and **code-switched / mixed English–Malay (`mixed`, e.g., Manglish)**.

Each review is analyzed across three core NLP tasks:

1. **Language Identification (`language`)**
   - Classes: `en` (English), `ms` (Bahasa Melayu), `mixed` (code-switched EN + BM).
2. **Overall Sentiment Classification (`sentiment` / `sentiment_id`)**
   - 3-class polarity:
     - `negative` (`0`)
     - `neutral` (`1`)
     - `positive` (`2`)
3. **Restaurant Aspect Detection (`aspect_*`)**
   - Multi-label binary presence (`0` or `1`) across four core restaurant dimensions:
     - `aspect_food` — Food, drinks, taste, menu quality, portion size, freshness.
     - `aspect_service` — Staff attitude, waiter responsiveness, speed, hospitality, delivery.
     - `aspect_price` — Cost, value for money, affordability, billing.
     - `aspect_ambiance` — Cleanliness, comfort, atmosphere, noise, seating, parking.

---

## 2. Planned Technical Architecture (Stages 1–4)

| Stage | Focus | Implemented Approach |
| --- | --- | --- |
| **Stage 0** *(Done)* | Project Setup | Modular repository structure, `.venv` (Python 3.13.5, CUDA 12.8), smoke tests. |
| **Stage 1** *(Done)* | Scope & Dataset Pipeline | Combine 5 open English & Malaysian restaurant/sentiment datasets (`26,025` deduplicated reviews) into a validated, zero-leakage unified schema. |
| **Stage 2** *(Done)* | Bilingual Preprocessing | Text cleaning, Malaysian dining & Gen-Z slang normalization (`7,212` tokens normalized), Malay `word2` reduplication expansion, and EN/BM/Mixed language identification. |
| **Stage 3** *(Done)* | NLP Modeling & Evaluation | Compare 4 trained sentiment architectures (**12-layer XLM-RoBERTa**, **6-layer DistilmBERT**, **TF-IDF + Logistic Regression**, **TF-IDF + Calibrated LinearSVC**) + bilingual aspect detector using Accuracy, Macro-F1, Precision, Recall, and per-language breakdown. |
| **Stage 4** *(Done)* | Interactive AI SaaS Platform | 7-page dark **Streamlit** SaaS application supporting live single-review inspection, batch CSV analysis, consumer insights, model benchmarks, and evidence-grounded AI assistant. |

---

## 3. Open Public Data Sources

To build a balanced, reproducible bilingual corpus without proprietary scraping or live API keys, ReviewSense AI combines **five open public datasets** totaling **26,025 deduplicated reviews** (`18,215` train / `3,906` validation / `3,904` test):

1. **Malaysia Google Maps Restaurant Reviews (`choonkhonng/malaysia-restaurant-review-datasets`, `malaysia_google_reviews` — 9,066 reviews)**
   - **Language**: English (`en`), untranslated raw Bahasa Melayu (`ms`), and Malaysian Manglish (`mixed`).
   - **Domain**: Real Malaysian restaurant reviews from Google Maps across major Malaysian states, recovering original untranslated Malay/Manglish text from raw Google review CSVs.
   - **Sentiment Mapping**: `1–2 stars -> negative (0)`, `3 stars -> neutral (1)`, `4–5 stars -> positive (2)`.

2. **Malay Multilingual Sentiments (`tyqiangz/multilingual-sentiments`, `malay` subset — 6,666 reviews)**
   - **Language**: Bahasa Melayu (`ms`) and naturally occurring code-switched Malaysian text (`mixed`), aggregated from open Malaya sentiment corpora.
   - **Sentiment Mapping**: Native 3-class labels (`negative (0)`, `neutral (1)`, `positive (2)`), prioritizing F&B, dining, service, and consumer review texts.

3. **Yelp Restaurant-Filtered Reviews (`Yelp/yelp_review_full` — 4,497 reviews)**
   - **Language**: English (`en`)
   - **Domain**: Customer reviews filtered specifically for restaurant/dining vocabulary.
   - **Sentiment Mapping**: `1–2 stars -> negative (0)`, `3 stars -> neutral (1)`, `4–5 stars -> positive (2)`.

4. **Malaysia TripAdvisor Restaurant Reviews (`choonkhonng/malaysia-restaurant-review-datasets`, `malaysia_tripadvisor_reviews` — 3,777 reviews)**
   - **Language**: English (`en`) & Malaysian dining terminology.
   - **Domain**: Verified Malaysian restaurant diner reviews from TripAdvisor (`10`–`50` bubble ratings mapped to 3-class polarity).

5. **SemEval-2014 Restaurant Reviews (`tomaarsen/setfit-absa-semeval-restaurants` — 2,019 reviews)**
   - **Language**: English (`en`)
   - **Domain**: Restaurant reviews with human-annotated aspect terms and sentiment polarities.
   - **Role**: Provides gold-standard restaurant sentences and human aspect annotations (`aspect_label_source = "human_annotated"`).

---

## 4. Unified Dataset Schema (`data/processed/reviews_unified.csv`)

Every record in the unified dataset strictly conforms to the following 12-column schema:

| Column | Type | Allowed Values / Description |
| --- | --- | --- |
| `review_id` | `string` | Unique identifier (e.g., `semeval_00001`, `yelp_00001`, `malay_00001`, `mygoogle_00001`, `mytrip_00001`). |
| `text` | `string` | Raw review text (non-empty, trimmed). |
| `language` | `string` | `en`, `ms`, or `mixed`. |
| `sentiment` | `string` | `negative`, `neutral`, or `positive`. |
| `sentiment_id` | `int` | `0` (`negative`), `1` (`neutral`), `2` (`positive`). |
| `aspect_food` | `int` | `1` if food/drink aspect is mentioned, else `0`. |
| `aspect_service` | `int` | `1` if service/staff aspect is mentioned, else `0`. |
| `aspect_price` | `int` | `1` if price/value aspect is mentioned, else `0`. |
| `aspect_ambiance` | `int` | `1` if ambiance/cleanliness/environment is mentioned, else `0`. |
| `aspect_label_source` | `string` | `human_annotated` (from SemEval aspect terms) or `lexicon_weak` (bilingual keyword tagging). |
| `source_dataset` | `string` | `semeval_2014_restaurants`, `yelp_review_full`, `multilingual_sentiments_malay`, `malaysia_google_reviews`, or `malaysia_tripadvisor_reviews`. |
| `split` | `string` | `train`, `val`, or `test` (deduplicated across splits to prevent data leakage). |

### Academic Integrity & Provenance Notes
- **Ground-Truth Sentiment**: All sentiment labels originate from the public datasets' ground-truth annotations or star ratings—never synthetic or fake model outputs.
- **Transparent Aspect Provenance**: The `aspect_label_source` column explicitly distinguishes human-annotated aspect records from bilingual lexicon-bootstrapped records so model evaluation can report metrics on gold-standard human annotations separately.
- **Leakage Prevention**: Normalized duplicate texts are removed before stratified train/validation/test assignment.
