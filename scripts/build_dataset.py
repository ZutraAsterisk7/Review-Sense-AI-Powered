"""CLI script to download, unify, validate, and summarize the Stage 1 bilingual dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable when invoked as `python scripts/build_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATASET_SUMMARY_PATH, UNIFIED_DATASET_PATH
from src.data.pipeline import build_unified_dataset


def main() -> int:
    print("Building ReviewSense AI unified bilingual dataset (Stage 1)...")
    df, summary = build_unified_dataset()
    print(f"\nSaved unified dataset : {UNIFIED_DATASET_PATH} ({len(df):,} rows)")
    print(f"Saved dataset summary : {DATASET_SUMMARY_PATH}")
    print("\n=== Dataset Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
