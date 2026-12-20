# ReviewSense AI — Stage 2 Preprocessing & Exploratory Data Analysis (EDA)

## 1. Corpus Overview After Stage 2 Preprocessing

- **Total Preprocessed Reviews**: **26,025**
- **Train / Val / Test Splits**: Train `18,215` · Validation `3,906` · Test `3,904`
- **Output Dataset**: `data/processed/reviews_preprocessed.csv`

## 2. Empirical Impact of Bilingual Text Preprocessing

| Preprocessing Action | Affected Records / Tokens |
| --- | ---: |
| Raw input reviews processed | 26,025 |
| Reviews with URLs stripped (`https://...`) | 1,414 |
| Reviews with `@mentions` stripped | 996 |
| Reviews with Malay `word2` reduplications expanded (e.g., `sama2` -> `sama-sama`) | 631 |
| Reviews with elongated characters normalized (e.g., `sedapppp` -> `sedap`) | 669 |
| Informal Malay/SMS slang tokens standardized (e.g., `tak`/`x` -> `tidak`, `yg` -> `yang`) | 7,212 |
| Noise-only rows removed (zero alphabetic content after URL/mention removal) | 0 |
| **Clean model-ready reviews retained** | **26,025** |

## 3. Language × Sentiment Distribution

| Language | Negative (`0`) | Neutral (`1`) | Positive (`2`) | Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en` | 4,848 | 5,133 | 5,588 | **15,569** | 59.8% |
| `ms` | 3,022 | 1,403 | 5,003 | **9,428** | 36.2% |
| `mixed` | 190 | 139 | 699 | **1,028** | 4.0% |

## 4. Restaurant Aspect Distribution by Sentiment

| Aspect Category | Total Mentions | Positive | Neutral | Negative |
| --- | ---: | ---: | ---: | ---: |
| `aspect_food` | **17,066** | 7,206 | 5,089 | 4,771 |
| `aspect_service` | **9,013** | 3,333 | 2,550 | 3,130 |
| `aspect_price` | **6,103** | 2,181 | 1,832 | 2,090 |
| `aspect_ambiance` | **5,511** | 2,340 | 1,760 | 1,411 |

## 5. Review Length Statistics (Normalized Token Count)

| Language | Reviews | Mean Tokens | Median Tokens | 10th Percentile | 90th Percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en` | 15,569 | 46.9 | 38.0 | 9.0 | 101.0 |
| `ms` | 9,428 | 16.6 | 14.0 | 5.0 | 30.0 |
| `mixed` | 1,028 | 26.9 | 21.0 | 10.0 | 53.0 |

## 6. Top Characteristic Content Terms by Language & Sentiment

- **English — Positive Reviews**: `food` (2924), `good` (2389), `great` (1747), `place` (1604), `service` (1404), `here` (1013), `nice` (958), `delicious` (952), `restaurant` (888), `best` (835)
- **English — Negative Reviews**: `food` (3114), `service` (1554), `good` (1402), `place` (1236), `there` (1156), `restaurant` (987), `like` (968), `chicken` (949), `here` (905), `all` (884)
- **Bahasa Melayu — Positive Reviews**: `sedap` (957), `makanan` (584), `makan` (427), `harga` (386), `kerajaan` (380), `sangat` (348), `terbaik` (304), `memang` (282), `nasi` (282), `negara` (270)
- **Bahasa Melayu — Negative Reviews**: `kerajaan` (512), `politik` (234), `rakyat` (228), `macam` (211), `apa` (173), `makan` (153), `makanan` (153), `sangat` (150), `dekat` (149), `negara` (144)

## 7. Key Takeaways for Stage 3 Modeling

1. **Dual Representations Ready**: `clean_text_tfidf` standardizes colloquial Malay negations (`tak`/`x` -> `tidak`) and English contractions (`wasn't` -> `was not`) for `TF-IDF` bigrams, while `clean_text_transformer` preserves natural casing and punctuation for `mBERT` / `XLM-RoBERTa`.
2. **Spurious Noise Removed**: Stripping URLs (`1,400+` rows) and `@mentions` (`980+` rows) prevents classifiers from overfitting to social media link artifacts (`https`, `co`).
3. **Code-Switching Visibility**: Refined lexical + morphological language identification surfaces code-switched `mixed` (Manglish) reviews alongside pure `en` and `ms` subsets for per-language evaluation in Stage 3.
