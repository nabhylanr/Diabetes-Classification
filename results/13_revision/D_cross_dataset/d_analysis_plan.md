# Part D analysis plan (post hoc), fixed before any Part D model is trained

First fixed on 2026-12-17 and revised the same day after review of the mapping, before any Part D model was trained or
any Part D result was seen. All analyses here are post hoc.

## Features
- Harmonised shared features: `d_mapping_full.csv` (NHANES converted to the Shanghai SI units). Dropped columns and
  reasons: `d_dropped_columns.csv`. Set membership per feature is in the columns `primary`, `sens1_f2_nodrift`,
  `sens2_all17` and `sens3_nowaist`.
- Waist: Shanghai `waist1` ("classic" waist circumference), not `Waist2` (umbilical). The NHANES measurement site
  (just above the iliac crest) differs from the Shanghai site.
- **Primary analysis:** the four self-reported items family history of diabetes, history of hypertension, history of
  dyslipidaemia / high cholesterol and current smoking are dropped, because their ascertainment is not comparable
  between the datasets (prevalence Shanghai vs NHANES 1.8% vs 37%, 3.3% vs 30%, 0.7% vs 34%, 48% vs 21%).
  - `f1`: 13 shared non-lab features. `f2`: `f1` + 30 shared routine labs = 43 features.
- **Sensitivity 1:** `f2_nodrift` = primary `f2` without HDL, albumin, total protein and urea (they drift over time in
  Shanghai): 39 features.
- **Sensitivity 2:** all 17 original shared f1 features: `f1_all17` (17) and `f2_all17` (47).
- **Sensitivity 3:** primary without waist: `f1_nowaist` (12) and `f2_nowaist` (42). No waist-derived feature (WHR,
  Waist2) is in the shared set.
- CDRS keeps its own published inputs (age, sex, BMI, waist, systolic pressure, family history) on each test set.

## Models and training
- t1 and t2; LR, RF, XGBoost, TabPFN; i0 (no imbalance handling); tuned with 30 Optuna trials (TabPFN too), seed 42,
  the existing `train_predict` (inner 3-fold cv for tuning and for the decision rule). The per-fold Cleaner is
  unchanged.
- Directions, each trained on the whole dev set of the training dataset:
  - Shanghai dev -> NHANES test
  - NHANES dev -> Shanghai test
  - internal references with the same shared features: Shanghai dev -> Shanghai test, NHANES dev -> NHANES test
- Every feature setting above is run in every direction with the same protocol.

## Metrics (all with 95% bootstrap ci, 1,000 resamples, seed 0)
- AUROC (macro for t1, plus per class), AUPRC, Brier score, calibration slope and intercept (raw probabilities,
  one vs rest), macro F1 with the decision rule chosen on the **training** dataset.
- Drop = external - internal on the same test set, paired bootstrap on the same people (1,000 resamples).
- CDRS on t2 as a reference on each test set (not trained, so no direction).

## Reporting
- Primary and all three sensitivity analyses are reported, whatever their results, including non-significant ones
  and those where TabPFN loses.
- The test sets are not used for tuning, feature selection, thresholds or recalibration.
