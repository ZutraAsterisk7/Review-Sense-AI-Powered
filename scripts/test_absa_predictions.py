
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.absa import (
    load_absa_model,
    predict_aspect_sentiment,
)


MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "absa"
    / "tfidf_logreg_absa.joblib"
)


def main():
    model = load_absa_model(MODEL_PATH)

    review = (
        "The food was delicious and reasonably priced, "
        "but the service was extremely slow."
    )

    print("=" * 60)
    print("ASPECT-BASED SENTIMENT PREDICTION TEST")
    print("=" * 60)

    print(f"\nReview: {review}")

    for aspect in ["food", "service", "price", "ambiance"]:
        result = predict_aspect_sentiment(
            model=model,
            text=review,
            aspect_category=aspect,
        )

        print(f"\nAspect: {aspect.upper()}")
        print(f"Predicted sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.4f}")

        print("Probabilities:")

        for sentiment, probability in result["probabilities"].items():
            print(f"  {sentiment}: {probability:.4f}")


if __name__ == "__main__":
    main()
