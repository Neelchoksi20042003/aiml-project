"""Evaluation metrics, top-K risk ranking metrics, and stratified cross-validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import CV_SPLITS, RANDOM_STATE, TOP_REVIEW_FRACTION


def precision_at_top_k(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    top_frac: float = TOP_REVIEW_FRACTION,
) -> float:
    """Compute default precision within the top `top_frac` risk-ranked accounts."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob, dtype=float)
    if len(y_arr) == 0:
        return 0.0
    if np.ptp(p_arr) == 0.0:
        return float(y_arr.mean())
    k = max(1, int(np.ceil(len(y_arr) * top_frac)))
    top_idx = np.argsort(p_arr, kind="stable")[::-1][:k]
    return float(y_arr[top_idx].mean())


def lift_at_top_k(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    top_frac: float = TOP_REVIEW_FRACTION,
) -> float:
    """Compute lift (Precision@TopK / base prevalence) for the top `top_frac` risk segment."""
    y_arr = np.asarray(y_true)
    base_rate = float(y_arr.mean())
    if base_rate == 0.0:
        return 0.0
    return precision_at_top_k(y_arr, y_prob, top_frac=top_frac) / base_rate


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    top_frac: float = TOP_REVIEW_FRACTION,
) -> dict[str, Any]:
    """Calculate primary Average Precision and all supporting classification/ranking metrics."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    y_pred = (p_arr >= threshold).astype(int)
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])

    return {
        "n_samples": int(len(y_arr)),
        "positive_rate": float(y_arr.mean()),
        "average_precision": float(average_precision_score(y_arr, p_arr)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "precision_at_top20": precision_at_top_k(y_arr, p_arr, top_frac=top_frac),
        "lift_at_top20": lift_at_top_k(y_arr, p_arr, top_frac=top_frac),
        "precision_at_top10": precision_at_top_k(y_arr, p_arr, top_frac=0.10),
        "lift_at_top10": lift_at_top_k(y_arr, p_arr, top_frac=0.10),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def evaluate_stratified_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run StratifiedKFold CV inside training data and return per-fold metrics."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        model = clone(estimator)
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_va)[:, 1]
        metrics = compute_classification_metrics(y_va, probs)
        metrics["fold"] = fold
        metrics["n_train"] = int(len(train_idx))
        rows.append(metrics)
    return pd.DataFrame(rows)


def summarize_cv_scores(cv_df: pd.DataFrame, metric: str = "average_precision") -> dict[str, float]:
    """Summarize mean, std, min, max, and min-max spread for a CV metric."""
    vals = cv_df[metric]
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "spread": float(vals.max() - vals.min()),
    }
