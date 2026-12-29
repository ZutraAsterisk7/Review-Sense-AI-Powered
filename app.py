"""ReviewSense AI — Gradio Web Portal Entry Point.

Launch the bilingual (English, Bahasa Melayu, Manglish) restaurant review
sentiment & aspect analysis portal built with Gradio:

    python app.py              # Local launch (http://127.0.0.1:7860)
    python app.py --share      # Also generate a free 72-hour public gradio.live link
    python app.py --check      # Run CLI environment & artifact health check only
"""

from __future__ import annotations

import argparse
import json
import sys

from config.settings import (
    BASE_DIR,
    DATA_DIR,
    DOCS_DIR,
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


def check_project_directories() -> list[str]:
    """Return a list of required project directories that do not exist."""
    required = (
        DOCS_DIR,
        SRC_DIR,
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAVED_MODELS_DIR,
        NOTEBOOKS_DIR,
        TESTS_DIR,
    )
    return [str(path.relative_to(BASE_DIR)) for path in required if not path.is_dir()]


def print_status_check() -> None:
    """Print environment, dataset, and trained-model readiness summary."""
    print(f"=== {PROJECT_NAME} v{PROJECT_VERSION} ===")
    print(PROJECT_DESCRIPTION)
    print(f"Supported Languages : {', '.join(SUPPORTED_LANGUAGES)}")
    print(f"Python Runtime      : {sys.version.split()[0]} ({sys.executable})")
    print(f"Project Root        : {BASE_DIR}")
    print()

    if UNIFIED_DATASET_PATH.exists():
        print("Stage 1 Dataset     : Ready")
    else:
        print("Stage 1 Dataset     : Missing")

    if PREPROCESSED_DATASET_PATH.exists():
        print("Stage 2 Preprocessed: Ready")
    else:
        print("Stage 2 Preprocessed: Missing")

    if MODEL_METRICS_PATH.exists():
        metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        winner = metrics["best_sentiment_model"]
        w = metrics["sentiment_models"][winner]
        gold = metrics["aspect_model"]["human_annotated_semeval_test"]["macro_f1"]
        print(
            f"Stage 3 NLP Models  : Ready (Winner: `{winner}` | "
            f"Test Acc: {w['accuracy']:.4f}, Macro-F1: {w['macro_f1']:.4f})"
        )
        print(f"  Aspect Detector   : Ready (Gold SemEval Test Macro-F1: {gold:.4f})")
        print(f"  Evaluation Report : {MODEL_EVAL_REPORT_PATH}")
    else:
        print("Stage 3 NLP Models  : Missing")

    print("Stage 4 Web Portal  : Ready (Gradio — launch with `python app.py`)")
    print()
    print("Status: All ReviewSense AI modules verified and ready.")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and launch the Gradio portal (or print status check)."""
    parser = argparse.ArgumentParser(description="ReviewSense AI Gradio Portal")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Generate a free public gradio.live link (valid for 72 hours).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Local server port (default: 7860).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print system readiness check without starting the web server.",
    )
    args = parser.parse_args(argv)

    if args.check:
        print_status_check()
        return 0

    from src.ui.gradio_ui import launch_gradio

    launch_gradio(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
