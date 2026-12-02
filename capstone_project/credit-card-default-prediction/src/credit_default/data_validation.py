"""Data loading (Excel .xls or CSV), schema validation, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    ALL_PREDICTIVE_RAW_COLS,
    DATA_RAW_PATH,
    EXPECTED_RAW_COLUMNS,
    ID_COL,
    RANDOM_STATE,
    TARGET_COL,
    TRAIN_FRACTION,
)


def load_raw_data(path: Path | str = DATA_RAW_PATH) -> pd.DataFrame:
    """Load raw credit card default dataset from Excel (.xls/.xlsx) or CSV."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python scripts/download_data.py` first."
        )
    if data_path.suffix.lower() in {".xls", ".xlsx"}:
        # UCI .xls has metadata row (X1..X23, Y) at row 0; true column headers at row 1
        df = pd.read_excel(data_path, header=1)
        if TARGET_COL not in df.columns:
            df = pd.read_excel(data_path, header=0)
    else:
        df = pd.read_csv(data_path)
    return df


def validate_raw_dataframe(df: pd.DataFrame, require_target: bool = True) -> dict[str, Any]:
    """Validate schema, target labels, missing values, duplicates, and code anomalies."""
    required = EXPECTED_RAW_COLUMNS if require_target else ALL_PREDICTIVE_RAW_COLS
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if len(df) == 0:
        raise ValueError("Input dataframe is empty.")

    if require_target:
        unexpected_targets = set(df[TARGET_COL].dropna().unique()) - {0, 1}
        if unexpected_targets:
            raise ValueError(f"Unexpected target values in '{TARGET_COL}': {unexpected_targets}")

    feature_cols = [c for c in ALL_PREDICTIVE_RAW_COLS if c in df.columns]
    summary: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "null_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_rows_exact": int(df.duplicated().sum()),
        "duplicate_rows_without_id": int(df[feature_cols].duplicated().sum()),
        "undocumented_education_rows": int(df["EDUCATION"].isin([0, 5, 6]).sum()),
        "undocumented_marriage_rows": int((df["MARRIAGE"] == 0).sum()),
        "negative_bill_amt1_rows": int((df["BILL_AMT1"] < 0).sum()),
    }
    if require_target:
        vc = df[TARGET_COL].value_counts().to_dict()
        summary["target_counts"] = {int(k): int(v) for k, v in vc.items()}
        summary["positive_rate"] = float(df[TARGET_COL].mean())
    return summary


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate non-ID predictive features X and binary target y."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataframe.")
    y = df[TARGET_COL].astype(int).copy()
    cols_to_drop = [c for c in (ID_COL, TARGET_COL) if c in df.columns]
    X = df.drop(columns=cols_to_drop).copy()
    return X, y


def prepare_inference_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and select predictive raw columns for inference (ignoring ID/target)."""
    missing = [c for c in ALL_PREDICTIVE_RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Input inference data missing required columns: {missing}")
    return df[ALL_PREDICTIVE_RAW_COLS].copy()


def stratified_train_test_split(
    df: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cross-sectional customer records with stratification on target."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_fraction,
        stratify=y,
        random_state=random_state,
    )
    return X_train.reset_index(drop=True), X_test.reset_index(drop=True), y_train.reset_index(drop=True), y_test.reset_index(drop=True)
