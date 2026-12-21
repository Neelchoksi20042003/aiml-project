# Standup Log — Credit Card Default Prediction Capstone

---

## Day 1 — Opening Standup

**Date:** 2026-11-25  
**Yesterday:** Project kickoff — dataset acquired, repository structure created.  
**Today:** Complete scoping template, 5 dataset checks, leakage audit, EDA, trivial baseline.  
**Blockers:** None. Dataset confirmed readable via xlrd (header=1).

## Day 1 — Closing Standup

**What was completed:**
- 5 dataset checks: shape (30,000×25), dtypes (all int64), missing values (0 NaN), duplicates (0 exact, 56 feature-profile), target distribution (22.12% positive)
- Leakage audit: ID excluded; PAY_* columns are pre-October 2005 — safe
- EDA signal checks: PAY_0 dominates; BILL_AMT can be negative (credit overpayments)
- Trivial baseline: CV AP = 0.2212, Lift@Top20% = 1.00×
- 1-Rule (PAY_0) baseline: CV AP = 0.4408, Lift@Top20% = 2.39×
- Stratified 80/20 split confirmed: Train=24,000, Test=6,000, both 22.12% positive

**Surprises:**
- EDUCATION has undocumented codes 0, 5, 6 (n=345)
- MARRIAGE has undocumented code 0 (n=54)
- BILL_AMT1 has 590 negative values (credit overpayments — valid, not errors)
- PAY_0 alone achieved 2.39× Lift@Top20%, exceeding the original 2.20× target; the Lift target was raised to 2.50× at that point.

**Tomorrow (Day 2):**
- Build strong baseline: Logistic Regression on 6 expert columns
- Build first real untuned model: RandomForestClassifier on all 23 columns
- Produce comparison table vs trivial and 1-rule baselines
- Decide lever for Day 3

---

## Day 2 — Opening Standup

**Date:** 2026-11-25  
**Yesterday:** Day 1 complete — scoping, EDA, trivial baseline (AP=0.2212), 1-rule baseline (AP=0.4408).  
**Today:** Strong baseline LR (6 cols) + untuned RF (all 23 cols). CV comparison table. Choose Day 3 lever.  
**Blockers:** None anticipated.  
**Expected outcome:** Strong baseline LR likely AP ~0.60–0.70 (PAY_0 + 5 more features). RF may underfit or overfit on defaults.

## Day 2 — Closing Standup

**What was completed:**
- Strong baseline (LR, 6 expert cols): CV AP = 0.4984 (spread 0.0368, [0.4819, 0.5187]), Lift@Top20% = 2.44×
- Untuned RF (all 23 cols): CV AP = 0.5367 (spread 0.0289, [0.5248, 0.5536]), Lift@Top20% = 2.52×
- RF gain over strong baseline = +0.0383 (exceeds fold spread 0.0289 — reliable improvement)
- Gap to GOOD ENOUGH (AP ≥ 0.55): +0.0132 (Lift@Top20% target 2.50× (observed 2.52×))

**Tomorrow (Day 3):**
- Test 6 candidate engineered features one at a time against untuned RF using 5-fold Stratified CV
- Record every experiment (kept, inconclusive, discarded) in `logs/feature_log.csv`
- Absorb stakeholder Top-10% review capacity constraint

---

## Day 3 — Opening Standup

**Date:** 2026-11-25  
**Yesterday:** Day 2 complete — LR strong baseline CV AP=0.4984, untuned RF CV AP=0.5368 (+0.0384 gain, gap +0.0132 to 0.55).  
**Today:** Test 6 domain/ratio/aggregation/trend/interaction features one at a time vs untuned RF, log all results in `feature_log.csv`, evaluate combination, track Top-10% capacity metric.  
**Blockers:** None.

## Day 3 — Closing Standup

**What was completed:**
- Tested 6 candidate features one at a time against Base Untuned RF (CV AP = 0.5367, spread = 0.0292)
- All 6 recorded in `logs/feature_log.csv`: `utilization_sep` (-0.0033), `pay_to_bill_ratio_sep` (-0.0019), `delinquency_count_6m` (-0.0012), `max_delinquency_6m` (-0.0033), `delinquency_trend` (-0.0008), `high_util_and_late` (-0.0018) → all `DISCARDED`
- Kept raw 23-feature pipeline (`best_features = ()`) for Day 4 tuning
- Absorbed stakeholder Top-10% capacity constraint into evaluation/inference tracking

---

## Day 4 — Opening Standup

**Date:** 2026-11-25  
**Yesterday:** Day 3 complete — all 6 engineered features decreased RF CV AP slightly and were honestly discarded in `feature_log.csv`.  
**Today:** Write tuning budget (`logs/tuning_budget.md`), run `RandomizedSearchCV` (`n_iter=20`), perform one-time test evaluation on 6,000-row holdout, run worst-20 and sliced error analysis, save final pipeline and `capstone_summary.json`.  
**Blockers:** None.

## Day 4 — Closing Standup (revised after audit)

- RandomizedSearchCV: 20 configurations, 5-fold Stratified CV.
- Untuned RF CV AP = 0.5367; fold spread = 0.0292. Tuned candidate CV AP = 0.5616; gain = +0.0249.
- Paired comparison on identical folds: mean AP improvement = +0.0249; tuned RF won 5/5 folds. The revised rule selects Tuned RF (CV AP = 0.5616).
- Descriptive test metrics for the selected Tuned RF: AP = 0.5489, ROC-AUC = 0.7753, Lift@Top20% = 2.51×, Lift@Top10% = 3.10×. Test AP is below 0.55; Lift is just above 2.50×. The holdout is not pristine.
- **Integrity disclosure:** earlier draft used test results to justify the tuned candidate; this test split is not pristine.

## Day 5 — Opening Standup

**Date:** 2026-11-25  
**Yesterday:** Day 4 corrected: select Tuned RF using positive paired-fold gain and 5/5 fold wins.  
**Today:** Re-run corrected Day 4 and Day 5 notebooks, verify CLI training/prediction and tests, complete a fresh-clone check and peer review, and finalize report and slides.  
**Blockers:** `xlrd` is required for the raw `.xls` file; install all pinned requirements first.

## Day 5 — Closing Standup (deliverables prepared; user verification pending)

- Project report, five-slide presentation, decision/feature/tuning logs, prediction script and unit tests are included.
- Seven automated tests passed in the previously verified user environment. The unseen-file CLI prediction workflow was previously verified with synthetic inference rows. Re-run both in a clean clone before submission.
- Fresh-clone execution and an actual peer review remain pending; do not claim either is complete until performed and recorded.
- The evaluation-integrity disclosure remains part of the submission.
