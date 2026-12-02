# Evaluation Integrity Note

During the first draft of Day 4, the held-out test set was evaluated for the tuned Random Forest and those test metrics were used to support selecting the tuned model. This was not compliant with the capstone's intended protocol, which requires model selection on training CV and a one-time test evaluation only after the choice is locked.

The package has been corrected to enforce the written CV rule: tuning gain (+0.0249 AP) was below the untuned model's fold-to-fold spread (0.0292), so the untuned RF is selected. The test metrics shown now are for this selected model and are descriptive. However, because the holdout was already inspected during the earlier draft, it cannot be represented as pristine or unbiased.

**Required next step for an independent estimate:** obtain a new external cohort or a later-period dataset that was not used during this project, define the evaluation protocol in advance, and evaluate the frozen pipeline once. Do not hide this note in a resume or presentation; be ready to explain the mistake and correction.
