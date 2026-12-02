"""Standalone prediction CLI: load saved model pipeline, score input CSV/Excel, write CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_default.config import DEFAULT_MODEL_PATH  # noqa: E402
from credit_default.inference import predict_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Credit Card Default risk predictions on a CSV or Excel file."
    )
    parser.add_argument("--input-csv", type=Path, required=True, help="Path to input CSV or .xls file.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Path to output CSV.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--top-fraction", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = predict_file(
        input_path=args.input_csv,
        output_csv=args.output_csv,
        model_path=args.model_path,
        threshold=args.threshold,
        top_review_fraction=args.top_fraction,
    )
    print(f"Predictions successfully written to {out_path}")


if __name__ == "__main__":
    main()
