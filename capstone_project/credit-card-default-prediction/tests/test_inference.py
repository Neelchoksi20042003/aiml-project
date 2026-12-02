"""End-to-end test for training, saving, loading, and batch CSV inference."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from credit_default.config import ALL_PREDICTIVE_RAW_COLS
from credit_default.inference import predict_file
from credit_default.train import build_logistic_regression_pipeline


def test_saved_pipeline_predict_csv_roundtrip(tmp_path: Path) -> None:
    rows = []
    for i in range(20):
        rows.append(
            {
                "ID": i + 100,
                "LIMIT_BAL": 30000 + i * 5000,
                "SEX": 1 if i % 2 == 0 else 2,
                "EDUCATION": 1 + (i % 3),
                "MARRIAGE": 1 + (i % 2),
                "AGE": 24 + i,
                "PAY_0": 2 if i % 4 == 0 else 0,
                "PAY_2": 1 if i % 4 == 0 else 0,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": -1,
                "PAY_6": -1,
                "BILL_AMT1": 25000 + i * 400,
                "BILL_AMT2": 20000,
                "BILL_AMT3": 18000,
                "BILL_AMT4": 15000,
                "BILL_AMT5": 12000,
                "BILL_AMT6": 10000,
                "PAY_AMT1": 500 if i % 4 == 0 else 3000,
                "PAY_AMT2": 2000,
                "PAY_AMT3": 2000,
                "PAY_AMT4": 2000,
                "PAY_AMT5": 2000,
                "PAY_AMT6": 2000,
                "default payment next month": 1 if i % 4 == 0 else 0,
            }
        )
    df = pd.DataFrame(rows)
    X = df[ALL_PREDICTIVE_RAW_COLS]
    y = df["default payment next month"]

    pipe = build_logistic_regression_pipeline(
        enabled_features=("utilization_sep", "delinquency_count_6m")
    )
    pipe.fit(X, y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)

    in_csv = tmp_path / "unseen.csv"
    out_csv = tmp_path / "preds.csv"
    df.drop(columns=["default payment next month"]).to_csv(in_csv, index=False)

    predict_file(in_csv, out_csv, model_path=model_path)
    preds_df = pd.read_csv(out_csv)

    assert len(preds_df) == 20
    assert {"prob_default", "predicted_default", "priority_top_k", "priority_rank"} <= set(preds_df.columns)
    assert preds_df["prob_default"].between(0.0, 1.0).all()
