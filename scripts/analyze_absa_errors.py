
import sys
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.absa import (
    load_absa_model,
    prepare_dataset,
)

MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "absa"
    / "tfidf_logreg_absa.joblib"
)

TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "semeval_absa_test.csv"
)

LABEL_NAMES = ["negative", "neutral", "positive"]


def main():
    model = load_absa_model(MODEL_PATH)
    df = pd.read_csv(TEST_PATH)

    X, y_true = prepare_dataset(df)
    y_pred = model.predict(X)

    df["actual"] = [
        LABEL_NAMES[label] for label in y_true
    ]

    df["predicted"] = [
        LABEL_NAMES[label] for label in y_pred
    ]

    print("=" * 65)
    print("ABSA PERFORMANCE BY ASPECT")
    print("=" * 65)

    for aspect in sorted(df["aspect_category"].unique()):
        subset = df[df["aspect_category"] == aspect]

        print(f"\n{'-' * 65}")
        print(f"ASPECT: {aspect.upper()}")
        print(f"Records: {len(subset)}")
        print(f"Accuracy: {accuracy_score(subset['actual'], subset['predicted']):.4f}")

        print(
            classification_report(
                subset["actual"],
                subset["predicted"],
                labels=LABEL_NAMES,
                zero_division=0,
            )
        )

    print("\n" + "=" * 65)
    print("INCORRECT PREDICTIONS")
    print("=" * 65)

    errors = df[df["actual"] != df["predicted"]]

    print(f"\nTotal incorrect: {len(errors)} / {len(df)}")

    for _, row in errors.head(15).iterrows():
        print(f"\nAspect: {row['aspect_category']}")
        print(f"Aspect term: {row['aspect_term']}")
        print(f"Actual: {row['actual']}")
        print(f"Predicted: {row['predicted']}")
        print(f"Review: {row['text']}")


if __name__ == "__main__":
    main()
