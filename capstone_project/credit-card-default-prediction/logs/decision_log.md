# Decision Log — Credit Card Default Prediction Capstone

Format: | Day | Decision | Alternatives Considered | What I Gave Up | Rationale |

---

## Day 1 — Scoping, EDA, and Trivial Baseline

| # | Decision | Alternatives Considered | What I Gave Up | Rationale |
|---|---|---|---|---|
| D1-01 | **Exclude `ID` column from all models** | Include ID as a feature | Potential spurious correlation from sequential ID | ID corr with target = −0.014; purely an index with no predictive meaning; including it could exploit arbitrary row order and create a spurious pattern |
| D1-02 | **Use StratifiedKFold CV, NOT TimeSeriesSplit** | TimeSeriesSplit (time-aware) | Temporal order preservation | Dataset is a cross-sectional snapshot of one fixed time window (Apr–Sep 2005); no meaningful time ordering; stratified split preserves class balance |
| D1-03 | **80/20 stratified train/test split** | 70/30, 90/10 | Larger training set (90/10) | 80/20 gives 6,000 holdout rows with 1,327 positives — statistically reliable; widely accepted standard |
| D1-04 | **Primary metric = Average Precision** | ROC-AUC, F1, Accuracy | Simpler metric (Accuracy) | Positive rate = 22.12% — class imbalance makes accuracy misleading; AP summarises the full precision-recall tradeoff across all thresholds |
| D1-05 | **GOOD ENOUGH = AP ≥ 0.55 AND Lift@Top20% ≥ 2.20×** | Lower thresholds | Easier target | PAY_0 alone = 0.44 AP and 2.39× Lift; a real model must meaningfully exceed the best single-feature heuristic |
| D1-06 | **Keep EDUCATION=0,5,6 and MARRIAGE=0 as a category** | Drop or impute as mode | Cleaner encoding | 345 rows have undocumented codes; dropping loses data; treating as "other/unknown" is conservative and correct |
| D1-07 | **Exclude no features beyond ID on Day 1** | Drop EDUCATION/MARRIAGE undocumented codes | Simpler feature space | Undocumented codes are small fraction (1.15%) and can be handled in preprocessing pipeline |

---

## Day 2 — First Model

| # | Decision | Alternatives Considered | What I Gave Up | Rationale |
|---|---|---|---|---|
| D2-01 | **Strong baseline = untuned LogisticRegression on 6 expert columns** | All 23 columns in LR; Decision Tree baseline | 17 extra features in baseline | Isolates domain-core signal (`LIMIT_BAL, AGE, PAY_0, PAY_2, BILL_AMT1, PAY_AMT1`); achieved CV AP=0.4984, Lift@Top20%=2.44× |
| D2-02 | **First real untuned model = RandomForestClassifier (all 23 cols, default params)** | XGBoost / GradientBoosting | Potentially higher untuned accuracy | Captures non-linear interactions across 6-month history; achieved CV AP=0.5368 (+0.0384 over strong baseline, exceeding 0.0289 fold spread) |
| D2-03 | **Choose Feature Engineering as Day 3 lever** | Immediate hyperparameter tuning | Faster tuning gains | Untuned RF is +0.0132 short of 0.55 AP target; 6-month payment/bill trajectories are unexploited in raw columns |

---

## Day 3 — Feature Engineering

| # | Decision | Alternatives Considered | What I Gave Up | Rationale |
|---|---|---|---|---|
| D3-01 | **Discard all 6 candidate engineered features for Random Forest** | Force-keep top 1-2 features anyway | Potential signal for linear models | Every candidate slightly reduced CV AP (`-0.0008` to `-0.0033`) vs Base RF (0.5367, spread 0.0292); correlated derived features dilute `max_features='sqrt'` splits in unregularised trees |
| D3-02 | **Absorb Top-10% capacity constraint without pipeline rebuild** | Re-train with custom Top-10% loss | Threshold-specific optimisation | Existing `evaluation.py` and `inference.py` already rank by probability and support `top_review_fraction=0.10` |

---

## Day 4 — Tuning and Error Analysis

| # | Decision | Alternatives Considered | What I Gave Up | Rationale |
|---|---|---|---|---|
| D4-01 | **Keep untuned RF as final model; tuned RF remains a CV-only candidate** | Select tuned RF because its mean CV AP is higher | Potential tuning gain / higher complexity | Tuned candidate gain (+0.0249) is below untuned fold spread (0.0292); per preregistered rule, retain untuned RF (CV AP=0.5367). Test metrics are descriptive because earlier draft consulted the holdout. |
| D4-02 | **Report GOOD ENOUGH target honestly as not met** | Claim the target is met | Clean "all green" badge | Selected untuned RF descriptive Test AP=0.5338 (<0.55); Lift@Top20%=2.49× passes. Do not round AP up or claim the target is met. |

---

## Day 5 — Handover

| # | Decision | Alternatives Considered | What I Gave Up | Rationale |
|---|---|---|---|---|
| D5-01 | **Expose risk ranking and threshold outputs as decision-support only** | Fixed 0.50 binary cutoff as the sole prioritization rule | A simpler single flag | Top20 precision is 55.17% (2.49× lift) and Top10 precision is 67.67% (3.06× lift) on descriptive test data. Review-capacity fractions are illustrative assumptions, not confirmed stakeholder policy. |


## Day 4 — Evaluation Integrity Correction

The earlier draft selected the tuned model using held-out test performance, which violates the capstone's test-set discipline. The final decision was corrected to follow the written CV rule (gain must exceed fold spread). The existing test results are disclosed as descriptive because the earlier selection step cannot be undone. A new external or later-period dataset is required for a pristine final validation.
