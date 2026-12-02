"""Tests for schema validation, ID exclusion, and stratified splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from credit_default.config import ALL_PREDICTIVE_RAW_COLS
from credit_default.data_validation import (
    prepare_features_and_target,
    stratified_train_test_split,
    validate_raw_dataframe,
)


def _make_sample_df(n: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "ID": i + 1,
                "LIMIT_BAL": 50000 + i * 10000,
                "SEX": 1 if i % 2 == 0 else 2,
                "EDUCATION": 2,
                "MARRIAGE": 1 if i % 3 else 2,
                "AGE": 25 + i,
                "PAY_0": 0 if i < 7 else 2,
                "PAY_2": 0,
                "PAY_3": -1,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 10000 + i * 500,
                "BILL_AMT2": 9500,
                "BILL_AMT3": 9000,
                "BILL_AMT4": 8500,
                "BILL_AMT5": 8000,
                "BILL_AMT6": 7500,
                "PAY_AMT1": 1000,
                "PAY_AMT2": 1000,
                "PAY_AMT3": 1000,
                "PAY_AMT4": 1000,
                "PAY_AMT5": 1000,
                "PAY_AMT6": 1000,
                "default payment next month": 1 if i % 5 == 0 else 0,
            }
        )
    return pd.DataFrame(rows)


def test_validate_raw_dataframe_passes() -> None:
    df = _make_sample_df(10)
    summary = validate_raw_dataframe(df)
    assert summary["n_rows"] == 10
    assert summary["n_cols"] == 25
    assert summary["target_counts"] == {0: 8, 1: 2}


def test_prepare_features_drops_id_and_target() -> None:
    df = _make_sample_df(10)
    X, y = prepare_features_and_target(df)
    assert "ID" not in X.columns
    assert "default payment next month" not in X.columns
    assert set(X.columns) == set(ALL_PREDICTIVE_RAW_COLS)
    assert len(X.columns) == len(ALL_PREDICTIVE_RAW_COLS)
    assert y.sum() == 2


def test_stratified_split_preserves_class_balance() -> None:
    df = _make_sample_df(20)
    X_train, X_test, y_train, y_test = stratified_train_test_split(df, train_fraction=0.75)
    assert len(X_train) == 15
    assert len(X_test) == 5
    assert y_train.sum() == 3
    assert y_test.sum() == 1


def test_validate_rejects_bad_target() -> None:
    df = _make_sample_df(5)
    df.loc[0, "default payment next month"] = 9
    with pytest.raises(ValueError, match="Unexpected target values"):
        validate_raw_dataframe(df)
