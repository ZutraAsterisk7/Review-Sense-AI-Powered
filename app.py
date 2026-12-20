"""Main entry point for ReviewSense AI (v1.0.0 — Streamlit Web App + CLI).

Supports two execution modes seamlessly:
1. Interactive Web Dashboard:
     streamlit run app.py
2. Command-Line Interface (status check or single-review JSON inference):
     python app.py
     python app.py --review "Makanan sedap tapi servis lambat"
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from config.settings import (
    BASE_DIR,
    DATA_DIR,
    DATASET_SUMMARY_PATH,
    DOCS_DIR,
    EDA_SUMMARY_PATH,
    MODEL_EVAL_REPORT_PATH,
    MODEL_METRICS_PATH,
    NOTEBOOKS_DIR,
    PREPROCESSED_DATASET_PATH,
    PROCESSED_DATA_DIR,
    PROJECT_DESCRIPTION,
    PROJECT_NAME,
    PROJECT_VERSION,
    RAW_DATA_DIR,
    SAVED_MODELS_DIR,
    SRC_DIR,
    SUPPORTED_LANGUAGES,
    TESTS_DIR,
    UNIFIED_DATASET_PATH,
)

REQUIRED_DIRECTORIES: tuple[Path, ...] = (
    DOCS_DIR,
    SRC_DIR,
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAVED_MODELS_DIR,
    NOTEBOOKS_DIR,
    TESTS_DIR,
)


def _is_running_in_streamlit() -> bool:
    """Return True when executed inside an active Streamlit ScriptRunContext."""
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def check_project_directories() -> list[Path]:
    """Return a list of any required project directories that are missing."""
    return [directory for directory in REQUIRED_DIRECTORIES if not directory.exists()]


def _print_system_status() -> int:
    missing = check_project_directories()

    print(f"=== {PROJECT_NAME} v{PROJECT_VERSION} ===")
    print(PROJECT_DESCRIPTION)
    print(
        f"Supported Languages : {', '.join(SUPPORTED_LANGUAGES)} "
        "(English, Bahasa Melayu, Mixed/Code-Switched)"
    )
    print(f"Python Runtime      : {platform.python_version()} ({sys.executable})")
    print(f"Project Root        : {BASE_DIR}")

    if missing:
        print("\nStatus: ERROR - Missing required directories:")
        for path in missing:
            print(f"  - {path}")
        return 1

    if UNIFIED_DATASET_PATH.exists() and DATASET_SUMMARY_PATH.exists():
        summary = json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))
        print(
            f"\nStage 1 Dataset     : Ready ({summary['total_rows']:,} unified reviews)"
        )
    else:
        print(
            "\nStage 1 Dataset     : Not built yet (run `python scripts/build_dataset.py`)"
        )

    if PREPROCESSED_DATASET_PATH.exists() and EDA_SUMMARY_PATH.exists():
        eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
        print(
            f"Stage 2 Preprocessed: Ready ({eda['total_preprocessed_rows']:,} cleaned reviews)"
        )
    else:
        print(
            "Stage 2 Preprocessed: Not built yet "
            "(run `python scripts/preprocess_dataset.py`)"
        )

    if MODEL_METRICS_PATH.exists():
        metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        winner = metrics["best_sentiment_model"]
        win_stats = metrics["sentiment_models"][winner]
        gold_aspect_f1 = metrics["aspect_model"]["human_annotated_semeval_test"]["macro_f1"]
        print(
            f"Stage 3 NLP Models  : Ready (Winner: `{winner}` | "
            f"Test Acc: {win_stats['accuracy']:.4f}, Macro-F1: {win_stats['macro_f1']:.4f})"
        )
        print(
            f"  Aspect Detector   : Ready (Gold SemEval Test Macro-F1: {gold_aspect_f1:.4f})"
        )
        print(f"  Evaluation Report : {MODEL_EVAL_REPORT_PATH}")
    else:
        print(
            "Stage 3 NLP Models  : Not trained yet "
            "(run `python scripts/train_and_evaluate.py`)"
        )

    print("Stage 4 Web UI      : Ready (launch with `streamlit run app.py`)")
    print("\nStatus: All ReviewSense AI modules verified and ready.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point supporting status verification or single-review CLI analysis."""
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} CLI")
    parser.add_argument(
        "--review",
        type=str,
        default=None,
        help="Analyze a restaurant review in English, Bahasa Melayu, or Manglish.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["xlm_roberta", "distilmbert", "tfidf_logreg", "tfidf_svm"],
        help="Sentiment model backend to use (defaults to highest-Macro-F1 model).",
    )
    args = parser.parse_args(argv if argv is not None else [])

    if not args.review:
        return _print_system_status()

    from src.nlp import ReviewSenseAnalyzer

    analyzer = ReviewSenseAnalyzer(backend=args.backend)
    result = analyzer.analyze(args.review)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


if _is_running_in_streamlit():
    from src.ui.dashboard import render_dashboard

    render_dashboard()
elif __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
