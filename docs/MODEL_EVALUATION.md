# ReviewSense AI — Stage 3 NLP Model Comparison & Evaluation Report

## 1. Experimental Setup

- **Dataset**: `data/processed/reviews_preprocessed.csv` (Train `18,215` · Validation `3,906` · Held-out Test `3,904`)
- **Leakage Prevention**: Stratified splits assigned after normalized-text deduplication.
- **Hardware Used**: `cuda (NVIDIA GeForce RTX 2050)` (FP16 Mixed Precision: `True`)
- **Winning Sentiment Architecture (by Test Macro-F1)**: **`xlm_roberta`** (XLM-RoBERTa Multilingual Transformer (`twitter-xlm-roberta-base-sentiment-multilingual`))

---

## 2. Overall 3-Class Sentiment Comparison (Held-Out Test Set)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall | Train Time (s) | Latency (ms/review) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Calibrated LinearSVC (Classical Baseline 2)** | 0.7024 | **0.6728** | 0.6945 | 0.6834 | 0.6711 | 8.4s | 0.300 ms |
| **TF-IDF + Logistic Regression (Classical Baseline 1)** | 0.7049 | **0.6900** | 0.7066 | 0.6890 | 0.6916 | 11.0s | 0.367 ms |
| **DistilmBERT Multilingual Transformer (`distilbert-base-multilingual-cased`)** | 0.6742 | **0.6670** | 0.6802 | 0.6709 | 0.6739 | 439.9s | 1.438 ms |
| **XLM-RoBERTa Multilingual Transformer (`twitter-xlm-roberta-base-sentiment-multilingual`)** | 0.7643 | **0.7486** | 0.7656 | 0.7485 | 0.7490 | 1143.9s | 2.653 ms |

---

## 3. Per-Language Sentiment Breakdown (`en` vs `ms` vs `mixed`)

| Model | English (`en`) Acc / Macro-F1 | Bahasa Melayu (`ms`) Acc / Macro-F1 | Mixed (`mixed`) Acc / Macro-F1 |
| --- | ---: | ---: | ---: |
| `tfidf_svm` | 0.7049 / **0.6976** | 0.6910 / **0.6006** | 0.7658 / **0.6082** |
| `tfidf_logreg` | 0.7118 / **0.7127** | 0.6910 / **0.6334** | 0.7278 / **0.6344** |
| `distilmbert` | 0.7049 / **0.7058** | 0.6208 / **0.5953** | 0.6962 / **0.6534** |
| `xlm_roberta` | 0.7585 / **0.7576** | 0.7690 / **0.7222** | 0.8101 / **0.7394** |

---

## 4. Per-Class F1 & Confusion Matrices

### TF-IDF + Calibrated LinearSVC (Classical Baseline 2)
- **Per-Class F1**: Negative `0.7065` · Neutral `0.5259` · Positive `0.7859`

| Actual \ Predicted | Pred Negative (`0`) | Pred Neutral (`1`) | Pred Positive (`2`) |
| --- | ---: | ---: | ---: |
| **Actual Negative (`0`)** | 869 | 150 | 189 |
| **Actual Neutral (`1`)** | 243 | 462 | 298 |
| **Actual Positive (`2`)** | 140 | 142 | 1411 |

### TF-IDF + Logistic Regression (Classical Baseline 1)
- **Per-Class F1**: Negative `0.7026` · Neutral `0.5868` · Positive `0.7805`

| Actual \ Predicted | Pred Negative (`0`) | Pred Neutral (`1`) | Pred Positive (`2`) |
| --- | ---: | ---: | ---: |
| **Actual Negative (`0`)** | 854 | 218 | 136 |
| **Actual Neutral (`1`)** | 208 | 607 | 188 |
| **Actual Positive (`2`)** | 161 | 241 | 1291 |

### DistilmBERT Multilingual Transformer (`distilbert-base-multilingual-cased`)
- **Per-Class F1**: Negative `0.6984` · Neutral `0.5701` · Positive `0.7325`

| Actual \ Predicted | Pred Negative (`0`) | Pred Neutral (`1`) | Pred Positive (`2`) |
| --- | ---: | ---: | ---: |
| **Actual Negative (`0`)** | 851 | 259 | 98 |
| **Actual Neutral (`1`)** | 189 | 653 | 161 |
| **Actual Positive (`2`)** | 189 | 376 | 1128 |

### XLM-RoBERTa Multilingual Transformer (`twitter-xlm-roberta-base-sentiment-multilingual`)
- **Per-Class F1**: Negative `0.7817` · Neutral `0.6291` · Positive `0.8349`

| Actual \ Predicted | Pred Negative (`0`) | Pred Neutral (`1`) | Pred Positive (`2`) |
| --- | ---: | ---: | ---: |
| **Actual Negative (`0`)** | 933 | 195 | 80 |
| **Actual Neutral (`1`)** | 170 | 648 | 185 |
| **Actual Positive (`2`)** | 76 | 214 | 1403 |

---

## 5. Multi-Label Restaurant Aspect Detection Evaluation

### 5.1 Gold-Standard Human-Annotated SemEval Restaurant Test Subset
- **Test Sentences**: `317` · **Macro-F1**: **0.8330** · **Exact Subset Match**: `0.6940`

| Aspect | Precision | Recall | F1-Score | Positive Support |
| --- | ---: | ---: | ---: | ---: |
| `food` | 0.9571 | 0.8105 | **0.8777** | 248 |
| `service` | 0.7273 | 0.9846 | **0.8366** | 65 |
| `price` | 0.5714 | 0.9600 | **0.7164** | 25 |
| `ambiance` | 0.8421 | 0.9697 | **0.9014** | 33 |

### 5.2 Full Bilingual Held-Out Test Set (`en` + `ms` + `mixed`)
- **Test Reviews**: `3904` · **Macro-F1**: **0.9496** · **Exact Subset Match**: `0.8770`

| Aspect | Precision | Recall | F1-Score | Positive Support |
| --- | ---: | ---: | ---: | ---: |
| `food` | 0.9720 | 0.9576 | **0.9648** | 2573 |
| `service` | 0.9443 | 0.9560 | **0.9501** | 1365 |
| `price` | 0.9467 | 0.9569 | **0.9518** | 928 |
| `ambiance` | 0.9342 | 0.9294 | **0.9318** | 779 |

---

## 6. DistilmBERT Fine-Tuning Progression

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6727 | 0.6333 | 0.7284 | **0.7211** | 377.0s |
| 2 | 0.5048 | 0.6373 | 0.7547 | **0.7407** | 410.8s |
| 3 | 0.3824 | 0.6372 | 0.7650 | **0.7493** | 331.3s |
