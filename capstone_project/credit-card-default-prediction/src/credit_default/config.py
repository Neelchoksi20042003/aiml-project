"""Central configuration, column schemas, and evaluation constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "final_credit_default_pipeline.joblib"
OUTPUTS_METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
OUTPUTS_PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
LOGS_DIR = PROJECT_ROOT / "logs"

RANDOM_STATE = 42
TRAIN_FRACTION = 0.80
CV_SPLITS = 5
TOP_REVIEW_FRACTION = 0.20

ID_COL = "ID"
TARGET_COL = "default payment next month"

RAW_NUMERIC_COLS = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

RAW_CATEGORICAL_COLS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
]

ALL_PREDICTIVE_RAW_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

# Day 2 strong-baseline expert subset (credit limit, latest delinquency, recent bill/payment, age)
STRONG_BASELINE_NUMERIC_COLS = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1"]
STRONG_BASELINE_CATEGORICAL_COLS: list[str] = []
STRONG_BASELINE_COLS = STRONG_BASELINE_NUMERIC_COLS + STRONG_BASELINE_CATEGORICAL_COLS

EXPECTED_RAW_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default payment next month",
]
