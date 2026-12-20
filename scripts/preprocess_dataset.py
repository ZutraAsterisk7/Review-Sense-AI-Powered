"""CLI script to run Stage 2 bilingual text preprocessing and generate the EDA report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    PREPROCESSED_DATASET_PATH,
)
from src.preprocessing.eda import build_preprocessed_dataset, generate_eda_artifacts


def main() -> int:
    print("Running Stage 2 bilingual preprocessing pipeline...")
    df, cleaning_impact = build_preprocessed_dataset()
    print(
        f"Saved preprocessed dataset : {PREPROCESSED_DATASET_PATH} ({len(df):,} rows)"
    )

    print("Generating Stage 2 Exploratory Data Analysis (EDA) artifacts...")
    eda_summary = generate_eda_artifacts(cleaning_impact=cleaning_impact)
    print(f"Saved EDA JSON summary     : {EDA_SUMMARY_PATH}")
    print(f"Saved EDA Markdown report  : {EDA_REPORT_PATH}")

    print("\n=== Cleaning Impact ===")
    print(json.dumps(cleaning_impact, indent=2))
    print("\n=== Language x Sentiment ===")
    print(json.dumps(eda_summary["language_by_sentiment"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
