# Credit Card Default Risk Prediction

**5-Day Machine Learning Capstone Project**

A machine learning project that predicts the likelihood of credit card payment default and ranks accounts by estimated default risk to support responsible human review and outreach.

---

## 1. Project Overview

Credit card providers need ways to identify accounts that may be at risk of missing their next payment. This project develops a classification pipeline to estimate the probability of default for each account.

The model is intended to help a credit-risk or collections team prioritize accounts for human review or supportive outreach.

**Important:** This model is a decision-support tool. It should not be used as an automatic credit approval, denial, or credit-limit decision system.

### Project Details

| Item | Description |
|---|---|
| Project | Credit Card Default Risk Prediction |
| Type | Binary classification |
| Dataset | UCI Default of Credit Card Clients |
| Dataset ID | 350 |
| Number of records | 30,000 |
| Predictive features | 23 |
| Target | `default payment next month` |
| Primary evaluation metric | Average Precision (AP) |
| Final selected model | Tuned Random Forest |

---

## 2. Dataset

The project uses the UCI Default of Credit Card Clients dataset.

The dataset contains historical credit-card customer information from Taiwan, including demographic details, credit limits, repayment status, bill statements, and previous payment amounts.

The historical billing and repayment information covers April–September 2005. The prediction target represents whether the customer defaulted on the next month's payment.

### Target Variable

`default payment next month`

- `1` — Customer defaulted.
- `0` — Customer did not default.

### Feature Handling

The dataset contains an `ID` column, which is an identifier rather than a predictive feature. It is excluded from model inputs.

The project uses 23 predictive features:

- Credit limit and age.
- Demographic categorical features.
- Repayment status history.
- Bill statement amounts.
- Previous payment amounts.

The target column is used for supervised training and evaluation, not as an inference input.

---

## 3. Business Objective

The objective is to rank customer accounts by their estimated probability of default.

This ranking can help a collections or credit-risk team prioritize a limited number of accounts for human review.

The project emphasizes:

- Identifying useful risk signals.
- Comparing baseline and machine learning models.
- Improving ranking performance.
- Avoiding target leakage.
- Maintaining a reproducible training and inference workflow.
- Documenting evaluation limitations honestly.

---

## 4. Evaluation Strategy

### Primary Metric: Average Precision

Average Precision (AP) is used as the primary metric because the project is a binary classification problem in which identifying the positive class is important.

The project also evaluates ranking performance using Lift at the top 20% of predicted-risk accounts.

### Day 1 Success Target

The initial project target was:

- Average Precision (AP) of at least 0.55.
- Lift@Top20% of at least 2.50×.

The Lift target was increased from 2.20× to 2.50× after the Day 1 `PAY_0` rule achieved a Lift of 2.39×.

### Model Selection

The final model-selection process uses training-set cross-validation.

The tuned and untuned Random Forest models were compared using paired per-fold Average Precision differences on the same folds.

The tuned model was selected because it achieved a positive mean paired improvement and won on all five folds.

The held-out test results are reported descriptively, with the evaluation-integrity limitation documented below.

---

## 5. Model Results

The following results are from the revised Day 4 model-selection workflow.

| Model / Benchmark | CV AP | Test AP | Test Lift@Top20% |
|---|---:|---:|---:|
| Trivial baseline | 0.2212 | — | 1.00× |
| `PAY_0` one-rule baseline | 0.4408 | — | 2.39× |
| Logistic Regression strong baseline | 0.4984 | — | 2.44× |
| Untuned Random Forest | 0.5367 | — | — |
| **Tuned Random Forest — Selected** | **0.5616** | **0.5489** | **2.51×** |

### Paired Cross-Validation Comparison

- Tuned Random Forest mean paired AP improvement: approximately `+0.0249`.
- Tuned model wins: `5 out of 5` folds.
- Final model selected: Tuned Random Forest.

### Result Interpretation

The selected tuned Random Forest achieved:

- Cross-validation AP: `0.5616`.
- Descriptive test AP: `0.5489`.
- Descriptive test Lift@Top20%: `2.51×`.

The selected model CV AP (`0.5616`) is above the AP target of `0.55`. On the descriptive test split, AP (`0.5489`) is slightly below that threshold while Lift@Top20% (`2.51×`) is just above `2.50×`. Because the holdout was inspected in an earlier draft, no overall target-attainment claim is made from these test results.

These test metrics must be interpreted in light of the evaluation-integrity caveat below.

---

## 6. Evaluation-Integrity Note

The first draft of the project selected the tuned Random Forest after inspecting held-out test results. This did not follow the intended rule of keeping the test set out of model selection and evaluating it only after the model choice was locked.

The project was subsequently revised:

1. Model selection was based on training-set cross-validation.
2. Tuned and untuned Random Forest models were compared using paired per-fold differences on identical folds.
3. The final selection rule used the mean paired improvement and the number of folds won by the tuned model.
4. The Day 4 and Day 5 notebooks were rerun after the revised decision rule.
5. The revised run calculated test metrics after the CV-based model choice was locked. However, the earlier draft inspection cannot be undone, so the metrics remain descriptive rather than a pristine, completely untouched estimate of generalization performance.

**This limitation is disclosed rather than hidden.** The test results should not be presented as an unbiased estimate from a test set that was never previously inspected.

See `reports/evaluation_integrity_note.md` for the detailed disclosure.

---

## 7. Project Workflow

The project is organized into five notebook-based learning stages.

| Day | Notebook | Main Activities |
|---|---|---|
| Day 1 | `Day01_Scoping_EDA_Baseline.ipynb` | Project scoping, data understanding, EDA, leakage checks, baseline |
| Day 2 | `Day02_First_Model.ipynb` | Initial preprocessing, model training, cross-validation |
| Day 3 | `Day03_Feature_Engineering.ipynb` | Feature engineering and model improvements |
| Day 4 | `Day04_Tuning_Error_Analysis.ipynb` | Hyperparameter tuning, paired comparison, error analysis, model selection |
| Day 5 | `Day05_Final_Review.ipynb` | Final evaluation review, pipeline checks, handover |

The notebooks document the project development process and the decisions made during each stage.

---

## 8. Repository Structure

```text
credit-card-default-prediction/
│
├── data/
│   ├── raw/
│   └── README.md
│
├── logs/
│
├── models/
│
├── notebooks/
│   ├── Day01_Scoping_EDA_Baseline.ipynb
│   ├── Day02_First_Model.ipynb
│   ├── Day03_Feature_Engineering.ipynb
│   ├── Day04_Tuning_Error_Analysis.ipynb
│   └── Day05_Final_Review.ipynb
│
├── outputs/
│   ├── metrics/
│   └── predictions/
│
├── presentation/
│   └── capstone_presentation.pptx
│
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── evaluation_integrity_note.md
│   └── final_report.md
│
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   └── predict.py
│
├── src/
│   └── credit_default/
│       ├── config.py
│       ├── data_validation.py
│       ├── error_analysis.py
│       ├── evaluation.py
│       ├── feature_engineering.py
│       ├── inference.py
│       ├── preprocessing.py
│       ├── train.py
│       └── tune.py
│
├── tests/
│
├── .gitignore
├── PROJECT_WALKTHROUGH.md
├── README.md
└── requirements.txt
```

Generated data files, trained model artifacts, and prediction CSV files are excluded from version control through `.gitignore`.

---

## 9. Installation and Setup

### Requirements

- Python 3.12
- pip
- Git (for cloning the repository)
- Windows PowerShell or another compatible terminal

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
cd credit-card-default-prediction
```

Replace the placeholder with your actual GitHub repository URL.

### Step 2: Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

### Step 3: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the Python executable inside `.venv` directly or follow your organization's execution policy.

### Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 10. Download the Dataset

Run:

```powershell
python scripts/download_data.py
```

The dataset is downloaded into:

```text
data/raw/default of credit card clients.xls
```

The project uses `xlrd` to read the `.xls` dataset. Its dependency is included in `requirements.txt`.

---

## 11. Run the Notebooks

Open Jupyter Notebook:

```powershell
jupyter notebook
```

Run the notebooks in order, from Day 1 through Day 5.

The Day 4 notebook creates the model-selection summary used by the final training script:

```text
outputs/metrics/capstone_summary.json
```

Run Day 4 before training the final model if this summary file does not exist.

---

## 12. Train the Final Model

Run:

```powershell
python scripts/train_model.py
```

The training script:

1. Loads the dataset.
2. Creates the stratified training and test partitions.
3. Reads the selected model and feature configuration from the Day 4 summary.
4. Builds the selected Random Forest pipeline.
5. Fits the pipeline using the training partition only.
6. Saves the trained pipeline.

The default model output is:

```text
models/final_credit_default_pipeline.joblib
```

The training script does not calculate test metrics.

---

## 13. Make Predictions on New Accounts

The prediction CLI accepts a separate CSV file containing new account records.

The inference CSV must contain the 23 predictive feature columns used by the project. It must not require the target column or the `ID` identifier.

The required input columns are:

```text
LIMIT_BAL
SEX
EDUCATION
MARRIAGE
AGE
PAY_0
PAY_2
PAY_3
PAY_4
PAY_5
PAY_6
BILL_AMT1
BILL_AMT2
BILL_AMT3
BILL_AMT4
BILL_AMT5
BILL_AMT6
PAY_AMT1
PAY_AMT2
PAY_AMT3
PAY_AMT4
PAY_AMT5
PAY_AMT6
```

Run the prediction script:

```powershell
python scripts/predict.py --input-csv "path\to\your_new_accounts.csv" --output-csv "outputs\predictions\new_predictions.csv"
```

Replace the input path with the location of your own CSV file.

The output includes:

- `prob_default` — estimated probability of default.
- `predicted_default` — predicted class using the configured threshold.
- `priority_top_k` — whether the account is included in the selected high-risk group.
- `priority_rank` — ranking by estimated default probability.

Optional arguments include:

```text
--model-path
--threshold
--top-fraction
```

For details, run:

```powershell
python scripts/predict.py --help
```

---

## 14. Run Tests

Run the project tests with:

```powershell
python -m pytest tests/ -v
```

The tests cover data validation, preprocessing, feature engineering, and inference functionality.

---

## 15. Reproducibility and Version-Control Practices

The repository is designed to keep source code and documentation separate from generated artifacts.

The `.gitignore` file excludes:

- Raw dataset files.
- Trained model files.
- Generated prediction CSV files.
- Python cache files.
- Virtual environments.
- Temporary notebook files.

The evaluation summary is retained so that the final training script can reproduce the selected model configuration.

For a clean repository handover:

1. Confirm that no dataset archive or large raw data file is committed.
2. Confirm that no trained model artifact is committed.
3. Install dependencies in a clean environment.
4. Run the notebooks and tests.
5. Test the repository from a fresh clone.
6. Arrange an independent peer review.

Do not claim that a fresh-clone test or peer review is complete until it has actually been performed.

---

## 16. Limitations

- The dataset represents historical Taiwan credit-card accounts from 2005 and may not reflect current customer behavior.
- Model performance may change across different populations, institutions, and time periods.
- Historical repayment behavior may not generalize to future economic conditions.
- The model estimates risk and does not establish that a customer will default.
- The evaluation-integrity caveat limits how the held-out test results should be interpreted.
- Predictions should support human review rather than replace responsible decision-making.

---

## 17. Project Deliverables

To regenerate the PDF after editing the Markdown report, install the pinned requirements and run `python scripts/build_report_pdf.py`.

The project includes:

- Five-day Jupyter notebook workflow.
- Reusable Python source package.
- Data download script.
- CLI training script.
- CLI prediction script.
- Saved-model training and inference workflow.
- Unit and inference tests.
- Final Markdown report.
- PDF report.
- Capstone presentation.
- Evaluation-integrity disclosure.
- Project walkthrough and documentation.
- Submission checklist and ML foundations review.

---

## 18. Final Project Summary

This capstone demonstrates an end-to-end machine learning workflow for credit card default-risk prediction.

It covers data understanding, exploratory analysis, preprocessing, feature engineering, baseline development, cross-validation, hyperparameter tuning, paired model comparison, model selection, error analysis, pipeline training, and CLI-based inference.

The final selected model is a Tuned Random Forest with cross-validation Average Precision of `0.5616`.

The project also documents its evaluation-integrity limitation transparently, making the work more reproducible and easier to review.

**The goal is not just to build a predictive model, but to demonstrate a responsible, documented, and reproducible machine learning workflow.**
