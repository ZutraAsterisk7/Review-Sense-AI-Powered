
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SEMEVAL_ABSA_DATASET_PATH


RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("CREATING LEAKAGE-FREE ABSA DATASET SPLITS")
    print("=" * 60)

    df = pd.read_csv(SEMEVAL_ABSA_DATASET_PATH)

    # First split: 90% development, 10% test.
    outer_splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    development_idx, test_idx = next(
        outer_splitter.split(
            df,
            y=df["sentiment_id"],
            groups=df["text"],
        )
    )

    development_df = df.iloc[development_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Second split: approximately 10% validation,
    # 80% training, from the development portion.
    inner_splitter = StratifiedGroupKFold(
        n_splits=9,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_idx, validation_idx = next(
        inner_splitter.split(
            development_df,
            y=development_df["sentiment_id"],
            groups=development_df["text"],
        )
    )

    train_df = development_df.iloc[train_idx].copy()
    validation_df = development_df.iloc[validation_idx].copy()

    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

    # Verify that review texts do not overlap.
    train_texts = set(train_df["text"])
    validation_texts = set(validation_df["text"])
    test_texts = set(test_df["text"])

    assert train_texts.isdisjoint(validation_texts)
    assert train_texts.isdisjoint(test_texts)
    assert validation_texts.isdisjoint(test_texts)

    output_dir = SEMEVAL_ABSA_DATASET_PATH.parent

    for split_name, split_df in splits.items():
        output_path = output_dir / f"semeval_absa_{split_name}.csv"

        split_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
        )

        print(f"\n{split_name.upper()}")
        print(f"Records: {len(split_df):,}")
        print(f"Unique reviews: {split_df['text'].nunique():,}")
        print(split_df["sentiment"].value_counts().to_string())
        print(f"Saved: {output_path}")

    print("\n" + "=" * 60)
    print("SPLIT VERIFICATION")
    print("=" * 60)
    print("Training and validation overlap: 0")
    print("Training and testing overlap: 0")
    print("Validation and testing overlap: 0")
    print("\nAll review groups are separated successfully.")


if __name__ == "__main__":
    main()
