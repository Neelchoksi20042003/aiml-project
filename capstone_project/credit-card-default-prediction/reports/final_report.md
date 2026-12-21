# Final Project Report — Credit Card Default Risk Prediction

## 1. Problem and Framing

A credit-risk or collections team wants to prioritize accounts for human review or supportive outreach before the next payment is due.

This project develops a machine learning model to estimate the likelihood of `default payment next month`.

The model is intended as a decision-support tool. It is not an automated lending, credit approval, denial, or credit-limit decision system.

**Dataset:** UCI Default of Credit Card Clients (Dataset ID 350).

- Number of records: 30,000
- Predictive features: 23, excluding the `ID` identifier
- Target: `default payment next month`
- Historical data: Taiwan credit-card accounts from 2005
- Positive-class prevalence: approximately 22.12%

The prediction point is after the September 2005 billing cycle and before the October 2005 target.

Because the positive class is imbalanced, Average Precision (AP) is the primary evaluation metric.

## 2. What Was Built

The project implements an end-to-end machine learning workflow using Python and scikit-learn.

The reusable pipeline combines preprocessing and model training so that transformations are fitted as part of the training process.

Project components include:

- Data loading and schema validation.
- Numeric and categorical preprocessing.
- Feature engineering utilities.
- Logistic Regression and Random Forest pipelines.
- Cross-validation and hyperparameter tuning.
- Evaluation metrics and error-analysis utilities.
- Model-selection summary.
- Saved model pipeline.
- Command-line training and prediction scripts.
- Unit and inference tests.
- Final report and presentation.

The final training script reads the selected model configuration from the Day 4 summary and fits the pipeline using the training partition only.

## 3. Experiments and Model Selection

### Day 1 — Baselines and Exploratory Analysis

- Trivial baseline CV AP: `0.2212`.
- One-rule `PAY_0` baseline CV AP: `0.4408`.
- The initial Lift@Top20% target was raised from `2.20×` to `2.50×` after the `PAY_0` rule achieved `2.39×`.

### Day 2 — First Models

- Logistic Regression strong baseline using six expert features: CV AP `0.4984`.
- Untuned Random Forest: CV AP `0.5367`.

### Day 3 — Feature Engineering

Six candidate features based on ratios, aggregations, trends, and interactions were tested individually.

The experiments showed small reductions in measured Random Forest CV AP, approximately `0.0008` to `0.0033`.

These candidate features were therefore discarded rather than retained without evidence of improvement.

### Day 4 — Hyperparameter Tuning and Model Selection

RandomizedSearchCV was used to tune the Random Forest model.

- Search budget: 20 configurations.
- Cross-validation: 5 folds.
- Primary scoring metric: Average Precision.

The revised selection procedure compares tuned and untuned models using paired per-fold AP differences on the same folds.

The selection rule requires:
1. A positive mean paired AP improvement.
2. The tuned model to win a majority of the folds.

The revised Day 4 results were:

- Mean paired AP improvement: approximately `+0.0249`.
- Tuned model wins: `5 out of 5` folds.
- Selected model: Tuned Random Forest.

The final model selection is based on training cross-validation, not the held-out test metrics.

## 4. Results

The following table reflects the revised Day 4 model-selection decision.

| Model / Benchmark | CV AP | Test AP | Test Lift@Top20% |
|---|---:|---:|---:|
| Trivial baseline | 0.2212 | — | 1.00× |
| `PAY_0` rule | 0.4408 | — | 2.39× |
| Logistic Regression strong baseline | 0.4984 | — | 2.44× |
| Untuned Random Forest | 0.5367 | — | — |
| **Tuned Random Forest — Selected** | **0.5616** | **0.5489** | **2.51×** |

### Paired Cross-Validation Comparison

| Comparison | Result |
|---|---:|
| Mean paired AP improvement | +0.0249 |
| Tuned model fold wins | 5 out of 5 |
| Final selection | Tuned Random Forest |

### Interpretation

The selected Tuned Random Forest achieved a cross-validation Average Precision of `0.5616`.

Its descriptive held-out test results were:

- Test AP: `0.5489`.
- Test Lift@Top20%: `2.51×`.

The selected model CV AP (`0.5616`) is above the AP target of `0.55`. On the descriptive test split, AP (`0.5489`) is slightly below that threshold while Lift@Top20% (`2.51×`) is just above `2.50×`. Because the holdout was inspected in an earlier draft, no overall target-attainment claim is made from these test results.

However, the test metrics must be interpreted in light of the evaluation-integrity limitation described in Section 6.

## 5. Error Analysis

The project includes error-analysis utilities and a Day 4 error-slice analysis to examine where model predictions may be less reliable.

Error analysis is useful for identifying groups of records with higher observed error rates and for understanding limitations in model behavior.

Any reported error slice should be interpreted alongside:
- Its sample size.
- Its observed error rate.
- The model version used to generate predictions.
- The limitations of the dataset.

Error rates are descriptive. They should not be interpreted as causal relationships or as proof of fairness across demographic groups.

Model-specific error-slice results should be associated with the correct selected model and its corresponding predictions.

## 6. Evaluation Integrity and Limitations

**Important evaluation-integrity disclosure**

An earlier draft inspected held-out test results while comparing the tuned and untuned Random Forest models.

This violated the intended evaluation protocol of using the test set only after model selection.

The model-selection procedure was subsequently revised to use training cross-validation and paired per-fold comparisons on identical folds.

The Day 4 and Day 5 notebooks were rerun after the revised decision process.

However, the earlier test-set inspection cannot be undone. Therefore:

- The reported test AP and Lift are descriptive results.
- They should not be presented as a pristine, completely untouched estimate of generalization performance.
- Independent validation on a new external or later-period dataset is needed for a stronger estimate of real-world performance.

### Dataset Limitations

The dataset represents a historical Taiwan credit-card population from 2005.

It may not represent:
- Current customer behavior.
- Current lending practices.
- Different countries or financial institutions.
- Current economic conditions.

In particular, these results should not be assumed to represent current Indian borrowers.

Before any real-world deployment, the model would require representative validation, probability calibration, drift monitoring, fairness and legal review, and human oversight.

## 7. Key Project Decisions

1. Exclude `ID` because it is an identifier rather than a predictive customer-behavior feature.
2. Use Average Precision as the primary metric because the positive class is imbalanced.
3. Keep preprocessing within the machine learning pipeline to support consistent training and validation.
4. Discard engineered features that did not improve measured cross-validation performance.
5. Select between tuned and untuned models using paired per-fold CV differences on identical folds and the tuned-model fold-win count.
6. Do not use held-out test metrics for model selection.
7. Treat predictions as a prioritization aid rather than an automatic credit decision.

## 8. Final Deliverables

The completed project structure includes:

- Five Jupyter notebooks covering the five-day workflow.
- Reusable Python source modules.
- Dataset download script.
- CLI model-training script.
- CLI prediction script.
- Model-persistence workflow (the trained artifact is generated locally and is not bundled in the clean source archive).
- Unit and inference tests.
- Evaluation metrics and model-selection summary.
- Final Markdown and PDF reports.
- Capstone presentation.
- Evaluation-integrity documentation.

## 9. Conclusion

This project demonstrates an end-to-end machine learning workflow for credit-card default-risk prediction.

It covers exploratory data analysis, preprocessing, feature engineering, baseline development, cross-validation, hyperparameter tuning, paired model comparison, model selection, error analysis, model persistence, and command-line inference.

The final selected model is a Tuned Random Forest with cross-validation Average Precision of `0.5616`.

The project also documents its evaluation-integrity limitation and the need for independent validation before any real-world application.

The primary outcome is a reproducible and documented machine learning workflow, with an explicit distinction between model-development results and the limitations of the available evaluation data.
