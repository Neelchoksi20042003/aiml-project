"""Tests for CreditFeatureEngineer pre-October-2005 transformations."""

from __future__ import annotations

import pandas as pd

from credit_default.feature_engineering import (
    CANDIDATE_FEATURE_NAMES,
    CreditFeatureEngineer,
    get_feature_columns,
)


def test_credit_feature_engineer_outputs_expected_values() -> None:
    df = pd.DataFrame(
        [
            {
                "LIMIT_BAL": 100000,
                "BILL_AMT1": 90000,
                "BILL_AMT2": 80000,
                "PAY_AMT1": 4000,
                "PAY_0": 2,
                "PAY_2": 2,
                "PAY_3": 0,
                "PAY_4": -1,
                "PAY_5": 0,
                "PAY_6": -1,
            },
            {
                "LIMIT_BAL": 50000,
                "BILL_AMT1": 0,
                "BILL_AMT2": -500,
                "PAY_AMT1": 1000,
                "PAY_0": -1,
                "PAY_2": -1,
                "PAY_3": -1,
                "PAY_4": -1,
                "PAY_5": -1,
                "PAY_6": -1,
            },
        ]
    )

    fe = CreditFeatureEngineer(enabled_features=CANDIDATE_FEATURE_NAMES)
    fe.fit(df)
    out = fe.transform(df)

    assert out.loc[0, "utilization_sep"] == 0.90
    assert out.loc[0, "pay_to_bill_ratio_sep"] == 0.05
    assert out.loc[0, "delinquency_count_6m"] == 2
    assert out.loc[0, "max_delinquency_6m"] == 2
    assert out.loc[0, "delinquency_trend"] == 3
    assert out.loc[0, "high_util_and_late"] == 1

    assert out.loc[1, "pay_to_bill_ratio_sep"] == 1.0  # non-positive bill fallback
    assert out.loc[1, "high_util_and_late"] == 0

    num_cols, _ = get_feature_columns(CANDIDATE_FEATURE_NAMES)
    assert "utilization_sep" in num_cols
    assert "high_util_and_late" in num_cols
