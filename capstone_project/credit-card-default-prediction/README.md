# Credit Card Default Risk Prediction — 5-Day ML Capstone

**Status:** Strong portfolio project structure; final evaluation has an integrity caveat (see below).

**Dataset:** UCI Default of Credit Card Clients (ID 350), 30,000 accounts, 23 predictive features after excluding `ID`.
**Target:** `default payment next month` (1 = default, 0 = no default).
**Primary metric:** Average Precision (AP).

## Business problem
A credit-risk or collections team wants to rank card accounts by likelihood of defaulting on the next month's payment, so it can prioritize human review or supportive outreach. The model is decision support—not an automatic credit approval, denial, or credit-limit decision.

## Dataset and prediction point
The dataset contains historical Taiwan credit-card account information from 2005. Billing and repayment history covers April–September 2005; the target records default next month (October 2005). `ID` is an identifier and is excluded from model inputs.

## Results (revised according to the Day 4 decision rule)

| Model / benchmark | CV AP | Test AP | Test Lift@Top20% |
|---|---:|---:|---:|
| Trivial baseline | 0.2212 | — | 1.00× |
| `PAY_0` one-rule baseline | 0.4408 | — | 2.39× |
| Logistic Regression strong baseline (6 columns) | 0.4984 | — | 2.44× |
| **Untuned Random Forest — selected** | **0.5367** | **0.5338** | **2.49×** |
| Tuned RF candidate (CV only; not selected) | 0.5616 | — | — |

Selected RF descriptive test metrics: ROC-AUC 0.7594, precision 0.6207, recall 0.3700, F1 0.4636, Precision@Top20% 55.17%, Precision@Top10% 67.67% (Lift@Top10% 3.06×).

**Day 1 target:** AP ≥ 0.55 AND Lift@Top20% ≥ 2.20×. The descriptive test result passes the lift criterion but does **not** meet the AP criterion (0.5338 < 0.55). Report this as not met.

## Critical evaluation-integrity note
The first draft selected the tuned Random Forest after inspecting the held-out test results. That violated the intended “test set once, after selection” protocol. The project has been corrected to follow the written CV decision rule: tuning gain (+0.0249 AP) was smaller than the untuned model's fold-to-fold spread (0.0292), so the untuned RF is selected. However, the earlier test inspection cannot be undone. **Treat the reported test metrics as descriptive, not as a pristine unbiased final estimate.** Before any production-style claim, obtain a genuinely new external or later-period validation dataset. See `reports/evaluation_integrity_note.md`.

## Five-day project flow
1. **Day 1 — Scope:** define decision, target, prediction point, dataset checks, leakage audit, focused EDA, trivial baseline.
2. **Day 2 — First model:** strong Logistic Regression baseline and one untuned Random Forest; compare on the same training CV.
3. **Day 3 — Feature engineering:** hypothesize, engineer in the pipeline, measure one feature at a time, keep/discard with evidence. All six candidates were discarded.
4. **Day 4 — Tuning and errors:** run the pre-budgeted random search, apply the CV-spread rule before test evaluation, inspect errors and slices.
5. **Day 5 — Handover:** saved pipeline, CLI training/prediction, tests, report, slides, retrospective, and peer-review activity.

See [`PROJECT_WALKTHROUGH.md`](PROJECT_WALKTHROUGH.md) for the learning sequence and file-by-file guide.

## Quickstart (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_data.py  # only if data/raw/*.xls is absent
python scripts/train_model.py
python scripts/predict.py --input-csv "data/raw/default of credit card clients.xls" --output-csv outputs/predictions/new_predictions.csv
python -m pytest tests/ -v
```

If PowerShell blocks activation, run the commands using the Python executable in `.venv` or follow your organization's execution policy. `xlrd` is required to read the supplied `.xls` file and is pinned in `requirements.txt`.

## Repository map

- `notebooks/Day01...Day05...ipynb` — daily capstone work in order
- `src/credit_default/` — reusable validation, preprocessing, features, training, evaluation, tuning, error analysis and inference
- `scripts/` — data download, model training and prediction CLI
- `tests/` — unit and inference round-trip tests
- `logs/` — decisions, feature experiments, tuning budget, standups and retrospective
- `reports/` — final Markdown and two-page PDF report, error tables and evaluation-integrity disclosure
- `PROJECT_WALKTHROUGH.md` / `SUBMISSION_CHECKLIST.md` — learning sequence and remaining verification steps
- `presentation/` — five-slide capstone presentation

## Before submitting

- Install requirements in a clean environment and run all five notebooks top-to-bottom. Day 4/5 notebook outputs were cleared after correcting the model-selection decision; rerun them so their output matches the revised files.
- Complete the manual fresh-clone test and peer-review worksheet; do not claim those activities are complete until you have actually done them.
- Do not claim the test split is untouched. Keep the integrity note in the repository and discuss it confidently in review.
