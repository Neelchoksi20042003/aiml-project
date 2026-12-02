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
from credit_default.evaluation import compute_classification_metrics  # noqa: E402
from credit_default.train import (  # noqa: E402
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)

# Updated after Day 3/4 selection to match final_report.md
DEFAULT_ENABLED_FEATURES: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and save Credit Default pipeline.")
    parser.add_argument("--data-path", type=Path, default=DATA_RAW_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model-type", choices=["rf", "logreg"], default="rf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_raw_data(args.data_path)
    X_train, X_test, y_train, y_test = stratified_train_test_split(df)

    if args.model_type == "logreg":
        pipe = build_logistic_regression_pipeline(enabled_features=DEFAULT_ENABLED_FEATURES)
    else:
        # Final model follows the Day 4 pre-registered decision rule: tuning gain
        # was smaller than the untuned model's fold-to-fold spread, so keep default RF.
        pipe = build_random_forest_pipeline(enabled_features=DEFAULT_ENABLED_FEATURES)

    pipe.fit(X_train, y_train)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_path)

    test_probs = pipe.predict_proba(X_test)[:, 1]
    metrics = compute_classification_metrics(y_test, test_probs)
    metrics["model_type"] = args.model_type
    metrics["enabled_features"] = list(DEFAULT_ENABLED_FEATURES)

    OUTPUTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUTS_METRICS_DIR / "final_train_cli_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model to: {args.model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(
        f"Test AP={metrics['average_precision']:.4f} | "
        f"ROC-AUC={metrics['roc_auc']:.4f} | "
        f"Precision@Top20%={metrics['precision_at_top20']:.4f} | "
        f"Lift@Top20%={metrics['lift_at_top20']:.2f}x"
    )


if __name__ == "__main__":
    main()
