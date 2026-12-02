"""Leakage-free preprocessing transformers built for scikit-learn Pipelines."""

from __future__ import annotations

from typing import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS


def build_preprocessor(
    numeric_cols: Sequence[str] = RAW_NUMERIC_COLS,
    categorical_cols: Sequence[str] = RAW_CATEGORICAL_COLS,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer with median imputation, optional scaling, and one-hot encoding."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, object, list[str]]] = [
        ("num", Pipeline(num_steps), list(numeric_cols)),
    ]

    if categorical_cols:
        cat_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), list(categorical_cols)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
