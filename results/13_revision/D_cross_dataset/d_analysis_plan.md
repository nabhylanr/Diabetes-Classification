# Part D analysis plan (post hoc), fixed before any Part D model is trained

Fixed on 2026-12-17, before any Part D result was seen. All analyses here are post hoc.

## Features
- Harmonised shared features: `d_mapping_full.csv` (17 f1 and 47 f2 features, NHANES converted to Shanghai SI units).
  Dropped columns and reasons: `d_dropped_columns.csv`.
- Settings: `f1` (shared non-lab), `f2` (shared f1 + shared routine labs).
- **Sensitivity analysis:** `f2_nodrift` = shared f2 without HDL, albumin, total protein and urea (43 features).
  These four labs drift over time in Shanghai. The sensitivity setting is run with exactly the same protocol as f2
  and reported next to it, whatever the result.

## Models and training
- t1 and t2; LR, RF, XGBoost, TabPFN; i0 (no imbalance handling); tuned with 30 Optuna trials (TabPFN too), seed 42,
  the existing `train_predict` (inner 3-fold cv for tuning and for the decision rule). The per-fold Cleaner is
  unchanged.
- Directions, each trained on the whole dev set of the training dataset:
  - Shanghai dev -> NHANES test
  - NHANES dev -> Shanghai test
  - internal references with the same shared features: Shanghai dev -> Shanghai test, NHANES dev -> NHANES test

## Metrics (all with 95% bootstrap ci, 1,000 resamples, seed 0)
- AUROC (macro for t1, plus per class), AUPRC, Brier score, calibration slope and intercept (raw probabilities,
  one vs rest), macro F1 with the decision rule chosen on the **training** dataset.
- Drop = external - internal on the same test set, paired bootstrap on the same people (1,000 resamples).
- CDRS on t2 as a reference on each test set (not trained, so no direction).

## Reporting
- Every result is reported, including non-significant ones and those where TabPFN loses.
- The test sets are not used for tuning, feature selection, thresholds or recalibration.
