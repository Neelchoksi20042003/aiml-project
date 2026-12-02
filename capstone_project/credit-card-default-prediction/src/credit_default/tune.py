"""Time-boxed RandomizedSearchCV inside scikit-learn Pipeline."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .config import CV_SPLITS, RANDOM_STATE
from .train import build_random_forest_pipeline


def run_random_forest_random_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    enabled_features: Sequence[str] = (),
    n_iter: int = 20,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[RandomizedSearchCV, pd.DataFrame]:
    """Run budgeted RandomizedSearchCV over RandomForest pipeline using StratifiedKFold."""
    base_pipe = build_random_forest_pipeline(
        enabled_features=enabled_features,
        rf_params={"n_jobs": -1},
    )
    param_distributions: dict[str, Any] = {
        "clf__n_estimators": [100, 150, 200, 300],
        "clf__max_depth": [6, 8, 10, 14, None],
        "clf__min_samples_leaf": [5, 10, 20, 40],
        "clf__min_samples_split": [10, 20, 40],
        "clf__max_features": ["sqrt", 0.3, 0.5],
        "clf__class_weight": [None, "balanced", "balanced_subsample"],
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="average_precision",
        cv=skf,
        n_jobs=1,
        random_state=random_state,
        return_train_score=True,
        verbose=0,
    )
    search.fit(X_train, y_train)

    results_df = (
        pd.DataFrame(search.cv_results_)
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )
    return search, results_df
