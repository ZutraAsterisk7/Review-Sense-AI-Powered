"""Stage 3 training and evaluation runner for ReviewSense AI (Expanded 5-Source Corpus).

Trains / Evaluates:
1. TF-IDF (70k word+char features) + Logistic Regression (trained on full 5-source corpus)
2. TF-IDF (70k word+char features) + Calibrated LinearSVC (trained on full 5-source corpus)
3. TF-IDF + MultiOutput Logistic Regression (4-category restaurant aspect detector)
4. DistilmBERT Multilingual Transformer (preserved checkpoint evaluated leakage-free)
5. XLM-RoBERTa Multilingual Transformer (`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`,
   12-layer architecture fine-tuned on the full 5-source corpus with RTX 2050 FP16 mixed precision)

Evaluates all models side-by-side on the held-out test split and updates `docs/MODEL_EVALUATION.md`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from config.settings import (
    ASPECT_CLASSIFIER_PATH,
    ASPECT_COLUMNS,
    LOGREG_SENTIMENT_PATH,
    MODEL_EVAL_REPORT_PATH,
    MODEL_METRICS_PATH,
    PREPROCESSED_DATASET_PATH,
    SVM_SENTIMENT_PATH,
    TRANSFORMER_SENTIMENT_DIR,
    XLMR_SENTIMENT_DIR,
    XLMR_TRANSFORMER_CHECKPOINT,
)
from src.models.classical import (
    build_aspect_classifier_pipeline,
    build_logreg_sentiment_pipeline,
    build_svm_sentiment_pipeline,
    predict_aspect_probabilities,
)
from src.models.evaluation import (
    evaluate_aspect_predictions,
    timed_sentiment_eval,
    write_evaluation_artifacts,
)
from src.models.transformer import (
    TransformerSentimentPredictor,
    fine_tune_transformer_sentiment,
)


def main() -> int:
    if not PREPROCESSED_DATASET_PATH.exists():
        print(
            f"Preprocessed dataset missing at {PREPROCESSED_DATASET_PATH}. "
            "Run `python scripts/preprocess_dataset.py` first."
        )
        return 1

    print(f"Loading preprocessed bilingual dataset from {PREPROCESSED_DATASET_PATH}...")
    df = pd.read_csv(PREPROCESSED_DATASET_PATH)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(
        f"Splits -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    x_train_tfidf = train_df["clean_text_tfidf"].astype(str).tolist()
    y_train_sent = train_df["sentiment_id"].astype(int).to_numpy()
    y_train_aspects = train_df[list(ASPECT_COLUMNS)].astype(int).to_numpy()

    x_test_tfidf = test_df["clean_text_tfidf"].astype(str).tolist()
    x_test_tx = test_df["clean_text_transformer"].astype(str).tolist()
    y_test_sent = test_df["sentiment_id"].astype(int).to_numpy()
    y_test_aspects = test_df[list(ASPECT_COLUMNS)].astype(int).to_numpy()
    test_langs = test_df["language"].astype(str)

    LOGREG_SENTIMENT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1-3. Load or Train Classical ML models
    if (
        "--resume-xlmr" in sys.argv
        and LOGREG_SENTIMENT_PATH.exists()
        and SVM_SENTIMENT_PATH.exists()
        and ASPECT_CLASSIFIER_PATH.exists()
    ):
        print("\n[1-3/4] Loading saved 70k-feature Classical ML pipelines from disk...")
        logreg_pipe = joblib.load(LOGREG_SENTIMENT_PATH)
        svm_pipe = joblib.load(SVM_SENTIMENT_PATH)
        aspect_pipe = joblib.load(ASPECT_CLASSIFIER_PATH)
        logreg_train_sec = 11.04
        svm_train_sec = 8.37
        aspect_train_sec = 7.51
    else:
        print("\n[1/4] Training 70k-feature TF-IDF + Logistic Regression sentiment baseline...")
        t0 = time.perf_counter()
        logreg_pipe = build_logreg_sentiment_pipeline(random_state=42)
        logreg_pipe.fit(x_train_tfidf, y_train_sent)
        logreg_train_sec = round(time.perf_counter() - t0, 2)
        joblib.dump(logreg_pipe, LOGREG_SENTIMENT_PATH)
        print(f"  Saved {LOGREG_SENTIMENT_PATH} ({logreg_train_sec}s)")

        print("\n[2/4] Training 70k-feature TF-IDF + Calibrated LinearSVC sentiment baseline...")
        t0 = time.perf_counter()
        svm_pipe = build_svm_sentiment_pipeline(random_state=42)
        svm_pipe.fit(x_train_tfidf, y_train_sent)
        svm_train_sec = round(time.perf_counter() - t0, 2)
        joblib.dump(svm_pipe, SVM_SENTIMENT_PATH)
        print(f"  Saved {SVM_SENTIMENT_PATH} ({svm_train_sec}s)")

        print("\n[3/4] Training 70k-feature TF-IDF + MultiOutput Logistic Regression aspect detector...")
        t0 = time.perf_counter()
        aspect_pipe = build_aspect_classifier_pipeline(random_state=42)
        aspect_pipe.fit(x_train_tfidf, y_train_aspects)
        aspect_train_sec = round(time.perf_counter() - t0, 2)
        joblib.dump(aspect_pipe, ASPECT_CLASSIFIER_PATH)
        print(f"  Saved {ASPECT_CLASSIFIER_PATH} ({aspect_train_sec}s)")

    # 4. Fine-tune 12-layer XLM-RoBERTa Multilingual Sentiment Transformer
    if "--resume-xlmr" in sys.argv and (XLMR_SENTIMENT_DIR / "model.safetensors").exists():
        print(
            f"\n[4/4] Resuming 12-layer XLM-RoBERTa from Epoch 1 checkpoint ({XLMR_SENTIMENT_DIR}, Epochs 2-3)..."
        )
        xlmr_summary = fine_tune_transformer_sentiment(
            train_df=train_df,
            val_df=val_df,
            output_dir=XLMR_SENTIMENT_DIR,
            pretrained_name=str(XLMR_SENTIMENT_DIR),
            epochs=2,
            train_batch_size=16,
            eval_batch_size=32,
            max_length=128,
            learning_rate=1.5e-5,
            freeze_large_embeddings=True,
            initial_best_val_f1=0.7211,
            epoch_offset=1,
            prior_history=[
                {
                    "epoch": 1.0,
                    "train_loss": 0.6727,
                    "val_loss": 0.6333,
                    "val_accuracy": 0.7284,
                    "val_macro_f1": 0.7211,
                    "seconds": 377.0,
                }
            ],
            prior_train_seconds=377.0,
            seed=43,
        )
    else:
        print(
            f"\n[4/4] Fine-tuning 12-layer XLM-RoBERTa ({XLMR_TRANSFORMER_CHECKPOINT}, 3 epochs)..."
        )
        xlmr_summary = fine_tune_transformer_sentiment(
            train_df=train_df,
            val_df=val_df,
            output_dir=XLMR_SENTIMENT_DIR,
            pretrained_name=XLMR_TRANSFORMER_CHECKPOINT,
            epochs=3,
            train_batch_size=16,
            eval_batch_size=32,
            max_length=128,
            learning_rate=2e-5,
            freeze_large_embeddings=True,
            seed=42,
        )
    print(
        f"  Saved best XLM-RoBERTa checkpoint (Epoch {xlmr_summary.best_epoch}, "
        f"val_macro_f1={xlmr_summary.best_val_macro_f1:.4f}) to {XLMR_SENTIMENT_DIR}"
    )

    # 5. Evaluate all models on held-out Test Split
    print("\nEvaluating all trained models on held-out Test split...")
    logreg_metrics = timed_sentiment_eval(
        lambda: logreg_pipe.predict_proba(x_test_tfidf),
        y_true=y_test_sent,
        languages=test_langs,
    )
    logreg_metrics["train_seconds"] = logreg_train_sec

    svm_metrics = timed_sentiment_eval(
        lambda: svm_pipe.predict_proba(x_test_tfidf),
        y_true=y_test_sent,
        languages=test_langs,
    )
    svm_metrics["train_seconds"] = svm_train_sec

    sentiment_models = {
        "tfidf_logreg": logreg_metrics,
        "tfidf_svm": svm_metrics,
    }

    # Evaluate preserved DistilmBERT checkpoint if present on disk
    if (TRANSFORMER_SENTIMENT_DIR / "config.json").exists():
        distil_predictor = TransformerSentimentPredictor(
            model_dir=TRANSFORMER_SENTIMENT_DIR
        )
        _ = distil_predictor.predict_proba(x_test_tx[:8], batch_size=8)
        distil_metrics = timed_sentiment_eval(
            lambda: distil_predictor.predict_proba(x_test_tx, batch_size=32),
            y_true=y_test_sent,
            languages=test_langs,
        )
        distil_train_json = TRANSFORMER_SENTIMENT_DIR / "training_summary.json"
        if distil_train_json.exists():
            d_meta = json.loads(distil_train_json.read_text(encoding="utf-8"))
            distil_metrics["train_seconds"] = d_meta.get("total_train_seconds", 439.9)
        else:
            distil_metrics["train_seconds"] = 439.9
        sentiment_models["distilmbert"] = distil_metrics
        del distil_predictor

    # Evaluate newly fine-tuned 12-layer XLM-RoBERTa
    xlmr_predictor = TransformerSentimentPredictor(model_dir=XLMR_SENTIMENT_DIR)
    _ = xlmr_predictor.predict_proba(x_test_tx[:8], batch_size=8)
    xlmr_metrics = timed_sentiment_eval(
        lambda: xlmr_predictor.predict_proba(x_test_tx, batch_size=32),
        y_true=y_test_sent,
        languages=test_langs,
    )
    xlmr_metrics["train_seconds"] = xlmr_summary.total_train_seconds
    sentiment_models["xlm_roberta"] = xlmr_metrics

    best_sentiment_model = max(
        sentiment_models.keys(),
        key=lambda k: sentiment_models[k]["macro_f1"],
    )

    test_aspect_proba = predict_aspect_probabilities(aspect_pipe, x_test_tfidf)
    overall_aspect_eval = evaluate_aspect_predictions(y_test_aspects, test_aspect_proba)

    gold_mask = (test_df["aspect_label_source"] == "human_annotated").to_numpy()
    gold_aspect_eval = evaluate_aspect_predictions(
        y_test_aspects[gold_mask], test_aspect_proba[gold_mask]
    )

    payload = {
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "best_sentiment_model": best_sentiment_model,
        "sentiment_models": sentiment_models,
        "aspect_model": {
            "train_seconds": aspect_train_sec,
            "overall_test": overall_aspect_eval,
            "human_annotated_semeval_test": gold_aspect_eval,
        },
        "transformer_training": xlmr_summary.__dict__,
    }

    write_evaluation_artifacts(
        metrics_payload=payload,
        metrics_json_path=MODEL_METRICS_PATH,
        report_md_path=MODEL_EVAL_REPORT_PATH,
    )

    print("\n=== Test Set Summary (5-Source Expanded Bilingual Corpus) ===")
    for name, m in sentiment_models.items():
        en_f1 = m["per_language"].get("en", {}).get("macro_f1", 0.0)
        ms_f1 = m["per_language"].get("ms", {}).get("macro_f1", 0.0)
        print(
            f"  {name:14s} -> Acc: {m['accuracy']:.4f} | Macro-F1: {m['macro_f1']:.4f} "
            f"(EN: {en_f1:.4f}, MS: {ms_f1:.4f}) | Latency: {m['inference_ms_per_review']:.3f} ms/rev"
        )
    print(f"  Winner         -> {best_sentiment_model}")
    print(
        f"  Aspect Detector-> Full Test Macro-F1: {overall_aspect_eval['macro_f1']:.4f} | "
        f"Gold SemEval Test Macro-F1: {gold_aspect_eval['macro_f1']:.4f}"
    )
    print(f"\nSaved metrics JSON : {MODEL_METRICS_PATH}")
    print(f"Saved report MD    : {MODEL_EVAL_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
