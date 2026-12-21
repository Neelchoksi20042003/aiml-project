"""Reproducible CLI entry point to train and save the final model pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_default.config import (  # noqa: E402
    DATA_RAW_PATH,
    DEFAULT_MODEL_PATH,
    OUTPUTS_METRICS_DIR,
)
from credit_default.data_validation import load_raw_data, stratified_train_test_split  # noqa: E402
from credit_default.train import (  # noqa: E402
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and save Credit Default pipeline.")
    parser.add_argument("--data-path", type=Path, default=DATA_RAW_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model-type", choices=["rf", "logreg"], default="rf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_raw_data(args.data_path)
    X_train, _X_test, y_train, _y_test = stratified_train_test_split(df)

    # Reuse the model-selection result produced by Day 4 using training CV only.
    summary_path = OUTPUTS_METRICS_DIR / "capstone_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "Run notebooks/Day04_Tuning_Error_Analysis.ipynb first to create "
            "outputs/metrics/capstone_summary.json."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    enabled_features = tuple(summary.get("best_features_added", []))
    selected_label = str(summary.get("final_model", "Untuned RF"))

    if args.model_type == "logreg":
        pipe = build_logistic_regression_pipeline(enabled_features=enabled_features)
    else:
        rf_params = {}
        if selected_label.startswith("Tuned RF"):
            rf_params = {
                key.removeprefix("clf__"): value
                for key, value in summary.get("tuned_candidate_params_cv_only", {}).items()
            }
        pipe = build_random_forest_pipeline(
            enabled_features=enabled_features,
            rf_params=rf_params,
        )

    pipe.fit(X_train, y_train)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_path)

    print(f"Saved model to: {args.model_path}")
    print("Training used the training partition only; no test metrics were computed.")


if __name__ == "__main__":
    main()
