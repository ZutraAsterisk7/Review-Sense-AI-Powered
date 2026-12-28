
import sys
from pathlib import Path

import pandas as pd

# Add project root to Python path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SEMEVAL_ABSA_DATASET_PATH
from src.data.pipeline import load_semeval_aspect_sentiment


def main():
    print("=" * 60)
    print("BUILDING SEMEVAL ASPECT-BASED SENTIMENT DATASET")
    print("=" * 60)

    df = load_semeval_aspect_sentiment()

    if df.empty:
        raise ValueError("The ABSA dataset is empty.")

    # Create output directory if necessary.
    SEMEVAL_ABSA_DATASET_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        SEMEVAL_ABSA_DATASET_PATH,
        index=False,
        encoding="utf-8",
    )

    print(f"\nDataset saved to: {SEMEVAL_ABSA_DATASET_PATH}")
    print(f"Total records: {len(df):,}")

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    print("\nAspect category distribution:")
    print(df["aspect_category"].value_counts())

    print("\nDuplicate review-category pairs:")
    print(
        df.duplicated(
            subset=["text", "aspect_category"]
        ).sum()
    )

    print("\nSample records:")
    print(
        df[
            [
                "aspect_category",
                "aspect_term",
                "sentiment",
                "text",
            ]
        ].head(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
