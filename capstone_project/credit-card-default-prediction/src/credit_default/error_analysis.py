"""Error analysis helpers: worst-case inspection and sliced error rates."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def build_error_table(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Build test prediction table sorted by absolute prediction error."""
    err_df = X_test.copy()
    err_df["actual"] = np.asarray(y_test, dtype=int)
    err_df["prob_default"] = np.asarray(y_prob, dtype=float)
    err_df["predicted"] = (err_df["prob_default"] >= threshold).astype(int)
    err_df["wrong"] = (err_df["predicted"] != err_df["actual"]).astype(int)
    err_df["abs_error"] = np.abs(err_df["actual"] - err_df["prob_default"])
    err_df["error_type"] = np.where(
        err_df["wrong"] == 0,
        "correct",
        np.where(err_df["actual"] == 1, "false_negative", "false_positive"),
    )
    return err_df.sort_values("abs_error", ascending=False)


def compute_error_slices(
    err_df: pd.DataFrame,
    categorical_cols: Sequence[str] = ("SEX", "EDUCATION", "MARRIAGE", "PAY_0"),
    numeric_cols: Sequence[str] = ("AGE", "LIMIT_BAL", "BILL_AMT1"),
    min_slice_rows: int = 30,
) -> pd.DataFrame:
    """Compute slice row counts, positive rates, and error rates across features."""
    overall_error = float(err_df["wrong"].mean())
    rows: list[dict[str, object]] = [
        {
            "feature": "OVERALL",
            "slice": "all",
            "rows": int(len(err_df)),
            "positive_rate": float(err_df["actual"].mean()),
            "error_rate": overall_error,
            "fn_rate": float((err_df["error_type"] == "false_negative").mean()),
            "fp_rate": float((err_df["error_type"] == "false_positive").mean()),
            "reliable_sample": True,
        }
    ]

    for col in categorical_cols:
        if col not in err_df.columns:
            continue
        for val, grp in err_df.groupby(col, observed=False):
            n = int(len(grp))
            rows.append(
                {
                    "feature": col,
                    "slice": str(val),
                    "rows": n,
                    "positive_rate": float(grp["actual"].mean()),
                    "error_rate": float(grp["wrong"].mean()),
                    "fn_rate": float((grp["error_type"] == "false_negative").mean()),
                    "fp_rate": float((grp["error_type"] == "false_positive").mean()),
                    "reliable_sample": n >= min_slice_rows,
                }
            )

    for col in numeric_cols:
        if col not in err_df.columns:
            continue
        binned = pd.qcut(err_df[col], q=4, duplicates="drop")
        for val, grp in err_df.groupby(binned, observed=False):
            n = int(len(grp))
            rows.append(
                {
                    "feature": f"{col}_quartile",
                    "slice": str(val),
                    "rows": n,
                    "positive_rate": float(grp["actual"].mean()),
                    "error_rate": float(grp["wrong"].mean()),
                    "fn_rate": float((grp["error_type"] == "false_negative").mean()),
                    "fp_rate": float((grp["error_type"] == "false_positive").mean()),
                    "reliable_sample": n >= min_slice_rows,
                }
            )

    return pd.DataFrame(rows)
