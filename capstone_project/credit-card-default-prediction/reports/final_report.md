# Final Project Report — Credit Card Default Risk Prediction

## 1. Problem and framing
A credit-risk/collections team wants to prioritize accounts for human review or supportive outreach before the next payment is due. The model estimates the likelihood of `default payment next month`; it is not an automated lending decision. The dataset is the UCI Default of Credit Card Clients dataset (30,000 rows, 23 predictive columns after excluding `ID`), a historical Taiwan dataset from 2005.

Prediction point: after the September 2005 billing cycle and before the October 2005 target. The `ID` field is an identifier and excluded. The target is imbalanced (about 22.12% positive), so Average Precision (AP) is the primary metric.

## 2. What was built
A scikit-learn Pipeline that keeps preprocessing and modelling together: numeric imputation, categorical imputation/one-hot encoding where applicable, and Random Forest. The repository also contains schema validation, feature engineering functions, evaluation metrics, error analysis, a saved model, CLI training/prediction scripts, and unit tests.

## 3. Experiments and model selection
- Day 1: trivial baseline CV AP = 0.2212; one-rule `PAY_0` baseline CV AP = 0.4408.
- Day 2: Logistic Regression strong baseline (6 expert features) CV AP = 0.4984; untuned RF CV AP = 0.5367.
- Day 3: six candidate features from ratio, aggregation, trend and interaction ideas were tested individually. All slightly reduced RF CV AP (−0.0008 to −0.0033), so all were discarded.
- Day 4: RandomizedSearchCV (20 configurations, 5-fold CV) found a tuned candidate CV AP = 0.5616, a +0.0249 gain. The untuned RF fold spread was 0.0292. Since the gain did not exceed the spread, the pre-registered rule required keeping the untuned RF. That is the final model in this revised package.

## 4. Results

| Model | CV AP | Test AP | Test Lift@Top20% |
|---|---:|---:|---:|
| Trivial baseline | 0.2212 | — | 1.00× |
| `PAY_0` rule | 0.4408 | — | 2.39× |
| Strong baseline LR | 0.4984 | — | 2.44× |
| **Selected untuned RF** | **0.5367** | **0.5338** | **2.49×** |
| Tuned RF candidate (not selected) | 0.5616 | — | — |

Selected model descriptive test metrics (n=6,000): ROC-AUC 0.7594, precision 0.6207, recall 0.3700, F1 0.4636, Precision@Top20% 55.17%, Precision@Top10% 67.67% (Lift@Top10% 3.06×).

Day 1 target: AP ≥ 0.55 and Lift@Top20% ≥ 2.20×. Lift passes; AP does not (0.5338). The target is **not met**.

## 5. Error analysis
The updated error-slice table identifies `PAY_0 == 1` as the worst reliable categorical slice (`n=688`, error rate about 35.2%) for the selected untuned model. This group includes customers one month late, where outcomes are uncertain: some default and some cure. Error rates are descriptive and should be reviewed with sample sizes, not interpreted as causal or as evidence of protected-group fairness.

## 6. Evaluation integrity and limitations
**Important:** an earlier draft inspected the held-out test results while choosing between the tuned and untuned models. That violates the intended test-set protocol. The model selection has been corrected to follow CV only, but the previous test inspection cannot be undone. Therefore the test metrics in this report are descriptive and not a pristine unbiased final estimate. Obtain a new external or later-period dataset for independent validation.

The dataset is a single 2005 Taiwan snapshot; it is not representative of current Indian borrowers or current lending practices. Before any real use, perform representative validation, calibration, drift monitoring, fairness/legal review, and human-in-the-loop assessment.

## 7. Key decisions
1. Exclude `ID` because it is an index, not customer behaviour.
2. Use AP because the positive class is imbalanced.
3. Keep preprocessing inside the Pipeline/CV.
4. Discard engineered features that did not improve measured CV AP.
5. Follow the written tuning rule: gain must exceed fold spread; otherwise keep the untuned model.
6. Treat the model as a prioritization aid, not an automatic credit decision.
