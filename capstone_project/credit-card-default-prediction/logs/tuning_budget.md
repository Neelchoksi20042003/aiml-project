# Tuning Budget — Day 4

Written before the search. The budget is fixed; do not extend it because a result is disappointing.

| Item | Budget / choice |
|---|---|
| Search | `RandomizedSearchCV` |
| Configurations | `n_iter=20` |
| CV | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Scoring | `average_precision` |
| Outer search jobs | `n_jobs=1` (Windows-safe) |
| Random Forest jobs | `n_jobs=-1` |
| Wall-clock cap | 5 minutes |
| Expected gain | +0.02 to +0.06 CV AP (hypothesis, not a guarantee) |
| Decision rule | Compare tuned and untuned AP on identical CV folds; select tuned only if mean paired AP difference is positive and it wins a majority of folds; otherwise keep untuned RF |

## Search space (actual sklearn Pipeline step is `clf`)

- `clf__n_estimators`: [100, 150, 200, 300]
- `clf__max_depth`: [6, 8, 10, 14, None]
- `clf__min_samples_leaf`: [5, 10, 20, 40]
- `clf__min_samples_split`: [10, 20, 40]
- `clf__max_features`: [`sqrt`, 0.3, 0.5]
- `clf__class_weight`: [None, `balanced`, `balanced_subsample`]

## Actual result

- Untuned RF CV AP: 0.5367; fold spread: 0.0292
- Tuned candidate CV AP: 0.5616; gain: +0.0249
- These are historical aggregate scores from the earlier evaluation. The paired-fold comparison on identical folds is the selection evidence. Fold spread is descriptive only and is not compared with the tuning gain.

An earlier draft used held-out test metrics to justify selecting the tuned model. This was a protocol error. It is disclosed in `reports/evaluation_integrity_note.md`; test metrics must be treated as descriptive.
