"""Standalone model loading and batch CSV/Excel inference."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_MODEL_PATH
from .data_validation import load_raw_data, prepare_inference_features


def load_saved_pipeline(model_path: Path | str = DEFAULT_MODEL_PATH):
    """Load a persisted scikit-learn Pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run `python scripts/train_model.py` first."
        )
    return joblib.load(path)


def predict_dataframe(
    model,
    df: pd.DataFrame,
    threshold: float = 0.50,
    top_review_fraction: float = 0.20,
) -> pd.DataFrame:
    """Run pipeline preprocessing + prediction and return enriched output DataFrame."""
    X = prepare_inference_features(df)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = df.copy()
    out["prob_default"] = np.round(probs, 6)
    out["predicted_default"] = preds

    k = max(1, int(np.ceil(len(out) * top_review_fraction)))
    top_idx = set(np.argsort(probs, kind="stable")[::-1][:k].tolist())
    out["priority_top_k"] = [idx in top_idx for idx in range(len(out))]
    out["priority_rank"] = (-probs).argsort(kind="stable").argsort(kind="stable") + 1
    return out


def predict_file(
    input_path: Path | str,
    output_csv: Path | str,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    threshold: float = 0.50,
    top_review_fraction: float = 0.20,
) -> Path:
    """Read input CSV or Excel file, run saved pipeline, and write predictions CSV."""
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    df = load_raw_data(in_path)
    model = load_saved_pipeline(model_path)
    out_df = predict_dataframe(
        model,
        df,
        threshold=threshold,
        top_review_fraction=top_review_fraction,
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_path
