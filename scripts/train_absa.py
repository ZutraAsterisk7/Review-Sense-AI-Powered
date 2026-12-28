
import sys
import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.absa import (
    train_absa_model,
    prepare_dataset,
    save_absa_model,
)


DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "saved_models" / "absa"

TRAIN_PATH = DATA_DIR / "semeval_absa_train.csv"
VALIDATION_PATH = DATA_DIR / "semeval_absa_validation.csv"
TEST_PATH = DATA_DIR / "semeval_absa_test.csv"

MODEL_PATH = MODEL_DIR / "tfidf_logreg_absa.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"

LABEL_NAMES = ["negative", "neutral", "positive"]


def evaluate_model(model, df, dataset_name):
    X, y_true = prepare_dataset(df)

    y_pred = model.predict(X)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2],
    )

    print(f"\n{'=' * 60}")
    print(f"{dataset_name.upper()} RESULTS")
    print(f"{'=' * 60}")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "records": int(len(df)),
    }


def main():
    print("=" * 60)
    print("TRAINING ASPECT-BASED SENTIMENT ANALYSIS MODEL")
    print("=" * 60)

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print(f"\nTraining records: {len(train_df)}")
    print(f"Validation records: {len(validation_df)}")
    print(f"Testing records: {len(test_df)}")

    print("\nTraining model...")
    model = train_absa_model(train_df)

    print("\nEvaluating on validation set...")
    validation_metrics = evaluate_model(
        model,
        validation_df,
        "Validation",
    )

    print("\nEvaluating on test set...")
    test_metrics = evaluate_model(
        model,
        test_df,
        "Test",
    )

    print("\nSaving trained model...")
    save_absa_model(model, MODEL_PATH)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = {
        "model": "TF-IDF + Logistic Regression (Aspect-Conditioned)",
        "dataset": "SemEval 2014 Restaurant Reviews",
        "training_records": len(train_df),
        "validation": validation_metrics,
        "test": test_metrics,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Model saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")


if __name__ == "__main__":
    main()
