# Retrospective — Credit Card Default Prediction Capstone

## What went well
- The target and prediction point were explicit; `ID` was excluded.
- The preprocessing and estimator were kept inside a scikit-learn Pipeline.
- Six engineered features were tested one at a time and all were discarded when they did not improve CV AP.
- The project includes a reusable package, CLI scripts, a reproducible model-training workflow, tests, error tables, report and presentation.

## What was harder than expected
- Domain features that sound useful did not improve the Random Forest; the experiment log helped avoid force-keeping them.
- Tuning improved mean CV AP. The correct comparison was the paired per-fold difference on identical folds: mean gain +0.0249, with tuned RF winning 5/5 folds.
- The first draft used held-out test results to select the tuned candidate. That was a methodological mistake. It has been disclosed and the final choice was corrected using training CV only to the Tuned RF, but the test split is no longer pristine; its metrics are descriptive only.

## What I would do differently
- Lock model-selection rules before evaluation and make the notebook enforce them in code.
- Keep a truly untouched later-period or external validation dataset for final evaluation.
- Calibrate probabilities and assess stability before interpreting scores as real probabilities.
- Test a boosted-tree model only after the evaluation protocol is secured.

## Biggest deployment risk
The data is a 2005 Taiwan snapshot. Current customer populations, economic conditions, lending policies and regulations differ. The model must not be used for real credit decisions without representative validation, fairness assessment, calibration, monitoring and human oversight.
