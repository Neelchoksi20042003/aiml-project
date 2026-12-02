"""Leakage-free credit risk feature engineering inside scikit-learn Pipelines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

CANDIDATE_FEATURE_NAMES = (
    "utilization_sep",
    "pay_to_bill_ratio_sep",
    "delinquency_count_6m",
    "max_delinquency_6m",
    "delinquency_trend",
    "high_util_and_late",
)

ENGINEERED_NUMERIC_FEATURES = set(CANDIDATE_FEATURE_NAMES)
ENGINEERED_CATEGORICAL_FEATURES: set[str] = set()


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer pre-October-2005 credit utilization, repayment, trend, and interaction features."""

    def __init__(self, enabled_features: Sequence[str] = ()) -> None:
        self.enabled_features = tuple(enabled_features)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CreditFeatureEngineer":
        unknown = set(self.enabled_features) - set(CANDIDATE_FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown candidate features: {sorted(unknown)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        enabled = set(self.enabled_features)

        if "utilization_sep" in enabled:
            df["utilization_sep"] = df["BILL_AMT1"] / np.maximum(df["LIMIT_BAL"], 1.0)

        if "pay_to_bill_ratio_sep" in enabled:
            df["pay_to_bill_ratio_sep"] = np.where(
                df["BILL_AMT2"] > 0,
                np.clip(df["PAY_AMT1"] / df["BILL_AMT2"], 0.0, 5.0),
                1.0,
            )

        if "delinquency_count_6m" in enabled:
            df["delinquency_count_6m"] = (df[PAY_STATUS_COLS] >= 1).sum(axis=1).astype(int)

        if "max_delinquency_6m" in enabled:
            df["max_delinquency_6m"] = df[PAY_STATUS_COLS].max(axis=1)

        if "delinquency_trend" in enabled:
            df["delinquency_trend"] = df["PAY_0"] - df["PAY_6"]

        if "high_util_and_late" in enabled:
            util = df["BILL_AMT1"] / np.maximum(df["LIMIT_BAL"], 1.0)
            df["high_util_and_late"] = ((util > 0.80) & (df["PAY_0"] >= 1)).astype(int)

        return df


def get_feature_columns(
    enabled_features: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Return numeric and categorical column lists for a given enabled feature set."""
    num_cols = list(RAW_NUMERIC_COLS)
    cat_cols = list(RAW_CATEGORICAL_COLS)
    for feat in enabled_features:
        if feat in ENGINEERED_NUMERIC_FEATURES:
            num_cols.append(feat)
        elif feat in ENGINEERED_CATEGORICAL_FEATURES:
            cat_cols.append(feat)
        else:
            raise ValueError(f"Unknown candidate feature: {feat}")
    return num_cols, cat_cols
