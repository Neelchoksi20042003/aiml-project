"""Tests for leakage-free preprocessing ColumnTransformer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_default.config import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS
from credit_default.preprocessing import build_preprocessor


def test_preprocessor_handles_missing_and_unseen_codes() -> None:
    row_base = {
        "LIMIT_BAL": 50000,
        "AGE": 30,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 12000,
        "BILL_AMT2": 11000,
        "BILL_AMT3": 10000,
        "BILL_AMT4": 9000,
        "BILL_AMT5": 8000,
        "BILL_AMT6": 7000,
        "PAY_AMT1": 1500,
        "PAY_AMT2": 1500,
        "PAY_AMT3": 1500,
        "PAY_AMT4": 1500,
        "PAY_AMT5": 1500,
        "PAY_AMT6": 1500,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 1,
    }
    row_two = dict(row_base, LIMIT_BAL=120000, AGE=42, SEX=2, EDUCATION=3, MARRIAGE=2)
    train_df = pd.DataFrame([row_base, row_two])

    test_df = train_df.iloc[[0]].copy()
    test_df.loc[0, "AGE"] = np.nan
    test_df.loc[0, "EDUCATION"] = 99  # Unseen category code

    pre = build_preprocessor(RAW_NUMERIC_COLS, RAW_CATEGORICAL_COLS, scale_numeric=True)
    X_tr = pre.fit_transform(train_df)
    X_te = pre.transform(test_df)

    assert X_tr.shape[0] == 2
    assert X_te.shape == (1, X_tr.shape[1])
    assert not np.isnan(X_te).any()
