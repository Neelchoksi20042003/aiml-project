"""Model pipeline constructors for baselines and candidate classifiers."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    RANDOM_STATE,
    STRONG_BASELINE_CATEGORICAL_COLS,
    STRONG_BASELINE_NUMERIC_COLS,
    TRAIN_FRACTION,
)
from .data_validation import prepare_features_and_target
from .feature_engineering import CreditFeatureEngineer, get_feature_columns
from .preprocessing import build_preprocessor


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = TRAIN_FRACTION,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split X, y arrays with stratification on y (cross-sectional dataset)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        train_size=train_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_trivial_baseline() -> DummyClassifier:
    """Create Day 1 trivial majority-class baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_strong_baseline_pipeline() -> Pipeline:
    """Create Day 2 strong baseline: untuned LogisticRegression on 6 obvious expert features."""
    preprocessor = build_preprocessor(
        numeric_cols=STRONG_BASELINE_NUMERIC_COLS,
        categorical_cols=STRONG_BASELINE_CATEGORICAL_COLS,
        scale_numeric=True,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def build_logistic_regression_pipeline(
    enabled_features: Sequence[str] = (),
    C: float = 1.0,
    class_weight: str | None = None,
) -> Pipeline:
    """Create full LogisticRegression pipeline with optional feature engineering."""
    num_cols, cat_cols = get_feature_columns(enabled_features)
    preprocessor = build_preprocessor(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        scale_numeric=True,
    )
    return Pipeline(
        steps=[
            ("features", CreditFeatureEngineer(enabled_features=enabled_features)),
            ("preprocess", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    enabled_features: Sequence[str] = (),
    rf_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Create RandomForestClassifier pipeline with optional feature engineering."""
    num_cols, cat_cols = get_feature_columns(enabled_features)
    preprocessor = build_preprocessor(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        scale_numeric=False,
    )
    params: dict[str, Any] = {"random_state": RANDOM_STATE, "n_jobs": -1}
    if rf_params:
        params.update(rf_params)
    return Pipeline(
        steps=[
            ("features", CreditFeatureEngineer(enabled_features=enabled_features)),
            ("preprocess", preprocessor),
            ("clf", RandomForestClassifier(**params)),
        ]
    )
