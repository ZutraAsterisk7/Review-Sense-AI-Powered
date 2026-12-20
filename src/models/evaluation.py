"""Academic evaluation metrics and Markdown report generator for Stage 3 NLP models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from config.settings import (
    ASPECT_CATEGORIES,
    ASPECT_COLUMNS,
    ID_TO_SENTIMENT,
    MODEL_EVAL_REPORT_PATH,
    MODEL_METRICS_PATH,
)


def evaluate_sentiment_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    languages: pd.Series,
    inference_seconds: float,
) -> dict[str, Any]:
    """Compute overall, per-class, and per-language metrics for a 3-class sentiment model."""
    y_pred = np.argmax(y_proba, axis=1)
    n_samples = len(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    per_class_p, per_class_r, per_class_f1, per_class_sup = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
        )
    )
    per_class = {
        ID_TO_SENTIMENT[i]: {
            "precision": round(float(per_class_p[i]), 4),
            "recall": round(float(per_class_r[i]), 4),
            "f1": round(float(per_class_f1[i]), 4),
            "support": int(per_class_sup[i]),
        }
        for i in range(3)
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    # Per-language evaluation ('en', 'ms', 'mixed')
    per_language: dict[str, dict[str, Any]] = {}
    for lang in ("en", "ms", "mixed"):
        mask = (languages == lang).to_numpy()
        count = int(mask.sum())
        if count == 0:
            continue
        lang_acc = float(accuracy_score(y_true[mask], y_pred[mask]))
        lang_f1 = float(
            f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
        )
        per_language[lang] = {
            "support": count,
            "accuracy": round(lang_acc, 4),
            "macro_f1": round(lang_f1, 4),
        }

    ms_per_review = (1000.0 * inference_seconds / max(1, n_samples))

    return {
        "test_samples": int(n_samples),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(weighted_f1, 4),
        "inference_total_seconds": round(inference_seconds, 3),
        "inference_ms_per_review": round(ms_per_review, 3),
        "per_class": per_class,
        "per_language": per_language,
        "confusion_matrix": cm,
    }


def timed_sentiment_eval(
    predict_proba_fn: Callable[[], np.ndarray],
    y_true: np.ndarray,
    languages: pd.Series,
) -> dict[str, Any]:
    """Time `predict_proba_fn` on the test split and return full evaluation metrics."""
    t0 = time.perf_counter()
    y_proba = predict_proba_fn()
    elapsed = time.perf_counter() - t0
    return evaluate_sentiment_predictions(
        y_true=y_true,
        y_proba=y_proba,
        languages=languages,
        inference_seconds=elapsed,
    )


def evaluate_aspect_predictions(
    y_true_aspects: np.ndarray,
    y_proba_aspects: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute multi-label precision, recall, and F1 across the 4 restaurant aspects."""
    y_pred = (y_proba_aspects >= threshold).astype(int)
    per_aspect: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []

    for idx, (cat, col) in enumerate(zip(ASPECT_CATEGORIES, ASPECT_COLUMNS)):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true_aspects[:, idx],
            y_pred[:, idx],
            average="binary",
            zero_division=0,
        )
        acc = float(accuracy_score(y_true_aspects[:, idx], y_pred[:, idx]))
        pos_support = int(y_true_aspects[:, idx].sum())
        f1s.append(float(f1))
        per_aspect[cat] = {
            "column": col,
            "accuracy": round(acc, 4),
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "positive_support": pos_support,
        }

    return {
        "samples": int(len(y_true_aspects)),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "exact_match_accuracy": round(
            float(np.all(y_true_aspects == y_pred, axis=1).mean()), 4
        ),
        "per_aspect": per_aspect,
    }


def write_evaluation_artifacts(
    metrics_payload: dict[str, Any],
    metrics_json_path: Path = MODEL_METRICS_PATH,
    report_md_path: Path = MODEL_EVAL_REPORT_PATH,
) -> None:
    """Save evaluation JSON and render a publication-ready Markdown evaluation report."""
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    sent_models = metrics_payload["sentiment_models"]
    best_model_key = metrics_payload["best_sentiment_model"]
    aspect_all = metrics_payload["aspect_model"]["overall_test"]
    aspect_gold = metrics_payload["aspect_model"]["human_annotated_semeval_test"]
    tx_meta = metrics_payload.get("transformer_training", {})

    pretty_names = {
        "tfidf_logreg": "TF-IDF + Logistic Regression (Classical Baseline 1)",
        "tfidf_svm": "TF-IDF + Calibrated LinearSVC (Classical Baseline 2)",
        "distilmbert": "DistilmBERT Multilingual Transformer (`distilbert-base-multilingual-cased`)",
        "xlm_roberta": "XLM-RoBERTa Multilingual Transformer (`twitter-xlm-roberta-base-sentiment-multilingual`)",
    }
    model_order = ("tfidf_svm", "tfidf_logreg", "distilmbert", "xlm_roberta")

    lines: list[str] = [
        "# ReviewSense AI — Stage 3 NLP Model Comparison & Evaluation Report",
        "",
        "## 1. Experimental Setup",
        "",
        f"- **Dataset**: `data/processed/reviews_preprocessed.csv` "
        f"(Train `{metrics_payload['splits']['train']:,}` · "
        f"Validation `{metrics_payload['splits']['val']:,}` · "
        f"Held-out Test `{metrics_payload['splits']['test']:,}`)",
        "- **Leakage Prevention**: Stratified splits assigned after normalized-text deduplication.",
        f"- **Hardware Used**: `{tx_meta.get('device_used', 'CPU')}` "
        f"(FP16 Mixed Precision: `{tx_meta.get('fp16_enabled', False)}`)",
        f"- **Winning Sentiment Architecture (by Test Macro-F1)**: **`{best_model_key}`** "
        f"({pretty_names.get(best_model_key, best_model_key)})",
        "",
        "---",
        "",
        "## 2. Overall 3-Class Sentiment Comparison (Held-Out Test Set)",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall | Train Time (s) | Latency (ms/review) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in model_order:
        if key not in sent_models:
            continue
        m = sent_models[key]
        lines.append(
            f"| **{pretty_names.get(key, key)}** | {m['accuracy']:.4f} | **{m['macro_f1']:.4f}** | "
            f"{m['weighted_f1']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | "
            f"{m.get('train_seconds', 0.0):.1f}s | {m['inference_ms_per_review']:.3f} ms |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Per-Language Sentiment Breakdown (`en` vs `ms` vs `mixed`)",
            "",
            "| Model | English (`en`) Acc / Macro-F1 | Bahasa Melayu (`ms`) Acc / Macro-F1 | Mixed (`mixed`) Acc / Macro-F1 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for key in model_order:
        if key not in sent_models:
            continue
        pl = sent_models[key]["per_language"]
        en_s = pl.get("en", {"accuracy": 0.0, "macro_f1": 0.0})
        ms_s = pl.get("ms", {"accuracy": 0.0, "macro_f1": 0.0})
        mx_s = pl.get("mixed", {"accuracy": 0.0, "macro_f1": 0.0})
        lines.append(
            f"| `{key}` | {en_s['accuracy']:.4f} / **{en_s['macro_f1']:.4f}** | "
            f"{ms_s['accuracy']:.4f} / **{ms_s['macro_f1']:.4f}** | "
            f"{mx_s['accuracy']:.4f} / **{mx_s['macro_f1']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Per-Class F1 & Confusion Matrices",
            "",
        ]
    )

    for key in model_order:
        if key not in sent_models:
            continue
        m = sent_models[key]
        pc = m["per_class"]
        cm = m["confusion_matrix"]
        lines.extend(
            [
                f"### {pretty_names.get(key, key)}",
                f"- **Per-Class F1**: Negative `{pc['negative']['f1']:.4f}` · "
                f"Neutral `{pc['neutral']['f1']:.4f}` · Positive `{pc['positive']['f1']:.4f}`",
                "",
                "| Actual \\ Predicted | Pred Negative (`0`) | Pred Neutral (`1`) | Pred Positive (`2`) |",
                "| --- | ---: | ---: | ---: |",
                f"| **Actual Negative (`0`)** | {cm[0][0]} | {cm[0][1]} | {cm[0][2]} |",
                f"| **Actual Neutral (`1`)** | {cm[1][0]} | {cm[1][1]} | {cm[1][2]} |",
                f"| **Actual Positive (`2`)** | {cm[2][0]} | {cm[2][1]} | {cm[2][2]} |",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 5. Multi-Label Restaurant Aspect Detection Evaluation",
            "",
            "### 5.1 Gold-Standard Human-Annotated SemEval Restaurant Test Subset",
            f"- **Test Sentences**: `{aspect_gold['samples']}` · **Macro-F1**: **{aspect_gold['macro_f1']:.4f}** · "
            f"**Exact Subset Match**: `{aspect_gold['exact_match_accuracy']:.4f}`",
            "",
            "| Aspect | Precision | Recall | F1-Score | Positive Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, st in aspect_gold["per_aspect"].items():
        lines.append(
            f"| `{cat}` | {st['precision']:.4f} | {st['recall']:.4f} | "
            f"**{st['f1']:.4f}** | {st['positive_support']} |"
        )

    lines.extend(
        [
            "",
            "### 5.2 Full Bilingual Held-Out Test Set (`en` + `ms` + `mixed`)",
            f"- **Test Reviews**: `{aspect_all['samples']}` · **Macro-F1**: **{aspect_all['macro_f1']:.4f}** · "
            f"**Exact Subset Match**: `{aspect_all['exact_match_accuracy']:.4f}`",
            "",
            "| Aspect | Precision | Recall | F1-Score | Positive Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, st in aspect_all["per_aspect"].items():
        lines.append(
            f"| `{cat}` | {st['precision']:.4f} | {st['recall']:.4f} | "
            f"**{st['f1']:.4f}** | {st['positive_support']} |"
        )

    if tx_meta.get("epoch_history"):
        lines.extend(
            [
                "",
                "---",
                "",
                "## 6. DistilmBERT Fine-Tuning Progression",
                "",
                "| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | Time (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ep in tx_meta["epoch_history"]:
            lines.append(
                f"| {int(ep['epoch'])} | {ep['train_loss']:.4f} | {ep['val_loss']:.4f} | "
                f"{ep['val_accuracy']:.4f} | **{ep['val_macro_f1']:.4f}** | {ep['seconds']:.1f}s |"
            )

    lines.append("")
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text("\n".join(lines), encoding="utf-8")
