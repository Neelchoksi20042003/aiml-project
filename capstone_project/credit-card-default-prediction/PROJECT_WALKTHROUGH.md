# Project Walkthrough — Credit Card Default Risk Prediction

## Start with the business question
A bank/collections team cannot manually give every account the same attention. The project ranks accounts by predicted chance of defaulting on the next month's payment. The target is already in the dataset, so this is a real binary classification problem rather than a label invented from a rule.

## Day 1 — Is this a problem we can responsibly solve?
**Question:** What decision is being supported, what is the prediction point, and can the data answer it?

1. `notebooks/Day01_Scoping_EDA_Baseline.ipynb` frames the problem and states assumptions.
2. `src/credit_default/data_validation.py` loads the Excel data, validates columns/target, and removes the ID from features.
3. The notebook checks target counts, missing values, duplicates, unusual codes, plausible values, leakage and the time dimension.
4. EDA tests the claim that repayment status carries signal.
5. A trivial classifier and a one-rule `PAY_0` benchmark establish the floor.

**What you think:** if the positive class is 22%, a model that always predicts the majority class has no useful ranking. AP is more informative than accuracy.

**Output:** scope, dataset audit, baseline, Day 1 success target and decision log.

## Day 2 — Can a real model beat the baseline?
**Question:** Does a simple explainable model already capture the obvious signal? Does a nonlinear model add value?

1. `notebooks/Day02_First_Model.ipynb` builds Logistic Regression on six expert-selected columns.
2. It then trains one default Random Forest on all 23 raw predictors.
3. Both use the same training split and CV folds; no tuning on Day 2.
4. Compare AP, fold spread and gap to the Day 1 target.

**Output:** strong baseline, first real model, comparison table, and a reason to choose feature engineering for Day 3.

## Day 3 — Can domain knowledge add information?
**Question:** Are ratios, trends, aggregations or interactions useful beyond raw columns?

`notebooks/Day03_Feature_Engineering.ipynb` tests six features one at a time. Every candidate follows the same loop: hypothesize → engineer inside the Pipeline → measure with CV → keep/discard. `logs/feature_log.csv` records the source, hypothesis, score change, folds improved and verdict.

All six candidates lowered CV AP slightly, so the correct result is to discard them. A negative result is still a valid experiment; do not force features into the model just to show feature engineering.

**Output:** feature log and selected raw-feature RF pipeline.

## Day 4 — Is tuning worth the effort, and where does the model fail?
**Question:** Does tuning improve AP consistently on the same validation folds? What kinds of accounts are misclassified?

1. `logs/tuning_budget.md` records the search space, 20 configurations, 5-fold CV, AP metric and time limit before tuning.
2. `src/credit_default/tune.py` runs RandomizedSearchCV using pipeline parameters prefixed `clf__`.
3. The selection rule is applied using training CV only. The tuned and untuned models are compared on identical folds: mean paired AP gain is +0.0249 and tuned RF wins all 5 folds. The selected model is Tuned Random Forest (CV AP 0.5616). The test set is not used for this decision.
4. Evaluate the selected model, create the worst-error table and slice error rates.
5. The earlier draft's test-set model selection is disclosed in `reports/evaluation_integrity_note.md`.

**Output:** selected model, metrics, error tables and honest limitations.

## Day 5 — Can another person run and understand it?
**Question:** Is this more than a notebook that works only on the author's machine?

- `src/credit_default/` contains reusable functions.
- `scripts/train_model.py` trains and saves the final selected pipeline.
- `scripts/predict.py` loads it and writes probabilities, binary predictions and priority ranks.
- `tests/` checks validation, preprocessing, feature creation and inference.
- `reports/final_report.md` summarizes decisions/results/limitations.
- `presentation/capstone_presentation.pptx` is the five-minute presentation.
- `logs/retrospective.md` captures what was learned.
- `logs/peer_review_worksheet.md` is a template; complete it during an actual peer review.

## Main files in execution order
1. `data/raw/default of credit card clients.xls` — original dataset.
2. `src/credit_default/config.py` — paths, target, feature lists and seeds.
3. `data_validation.py` — loading, checks, split and target preparation.
4. `preprocessing.py` — imputation and encoding inside model Pipeline.
5. `feature_engineering.py` — optional derived features (none retained for final RF).
6. `train.py` — builds LR/RF pipelines.
7. `evaluation.py` — AP, ROC-AUC, threshold metrics, Top-K precision/lift and CV.
8. `tune.py` — budgeted random search.
9. `error_analysis.py` — worst errors and subgroup/slice rates.
10. `inference.py` — saved model loading and batch prediction.
11. `scripts/` + `tests/` — reproducibility and handover.

## Interview explanation in one minute
“I framed a credit-default risk-ranking problem using a real UCI dataset. I audited the target and prediction point, excluded the ID, and used Average Precision because default is imbalanced. I compared a trivial baseline, a PAY_0 rule, Logistic Regression and Random Forest. I tested six engineered features and discarded them because CV AP fell. I ran a fixed-budget random search and compared tuned versus untuned AP on identical folds. The tuned model had a +0.0249 mean paired gain and won 5/5 folds, so the revised selection rule chose Tuned Random Forest. I packaged preprocessing and prediction in a pipeline, wrote CLI scripts and tests, and documented a test-set selection mistake from the earlier draft instead of hiding it. The reported test metrics are descriptive because an earlier draft inspected the holdout; independent later-period validation is the next step.”
