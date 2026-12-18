# Part D analysis plan (post hoc), fixed before any Part D model is trained

First fixed on 2026-12-17 and revised twice the same day after review of the mapping, before any Part D model was
trained or any Part D result was seen. All analyses here are post hoc.

## Features
- Harmonised shared features: `d_mapping_full.csv` (NHANES converted to the Shanghai SI units). Dropped columns and
  reasons: `d_dropped_columns.csv`.
- Waist: Shanghai `waist1` ("classic" waist circumference), not `Waist2` (umbilical). The NHANES measurement site
  (just above the iliac crest) differs from the Shanghai site.
- Fixed rules, applied identically to both datasets after harmonisation (no learning): age capped at 80 (NHANES is
  top-coded at 80; 85 in 2005-2006), and the Shanghai implausible-value rules for shared features (creatinine < 35
  umol/L, height < 120 cm with BMI, systolic <= diastolic pressure, LDL > total cholesterol -> missing). Counts:
  `d_fixed_rule_counts.csv`.
- **Primary analysis (the main result, whatever it shows):** all eight self-reported history items are dropped because
  their ascertainment is not comparable between the datasets: family history of diabetes, history of hypertension,
  dyslipidaemia / high cholesterol, current smoking, heart failure, angina, heart attack, stroke.
  - `f1`: 9 shared non-lab features. `f2`: `f1` + 30 shared routine labs = 39 features.
- **Sensitivity 1:** `f2_nodrift` = primary `f2` without HDL, albumin, total protein and urea (they drift over time in
  Shanghai): 35 features.
- **Sensitivity 2:** all 17 original shared f1 features, including the eight history items: `f1_all17` (17) and
  `f2_all17` (47).
- **Sensitivity 3:** primary without waist: `f1_nowaist` (8) and `f2_nowaist` (38). No waist-derived feature (WHR,
  Waist2) is in the shared set.
- CDRS keeps its own published inputs (age, sex, BMI, waist, systolic pressure, family history) on each test set.

## Models and training
- t1 and t2; LR, RF, XGBoost, TabPFN; i0 (no imbalance handling); tuned with 30 Optuna trials (TabPFN too), seed 42,
  the existing `train_predict`.
- All learned preprocessing (per-fold Cleaner: column dropping, log transform, imputation; LR scaling) and the
  decision rule come from the training dataset only.
- Each model is fitted once on the whole dev set of its training dataset and scored on **both** test sets, so the
  internal reference and the cross-dataset result come from the same fit: 2 training sets x 7 settings x 2 tasks x
  4 models = 112 fits (28 TabPFN). Nothing is fitted twice.

## Metrics (all with 95% bootstrap ci, 1,000 resamples, seed 0)
- AUROC (macro for t1, plus per class), AUPRC, Brier score, calibration slope and intercept (raw probabilities,
  one vs rest), macro F1 with the decision rule chosen on the **training** dataset.
- Drop = external - internal on the same test set (model trained on the other dataset minus model trained on the
  test set's own dataset), paired bootstrap on the same people (1,000 resamples), Holm over the four models within
  each test set, setting, task and metric.
- AUPRC and Brier depend on prevalence: they are compared only between models scored on the same test set, never
  across the two test sets.
- CDRS on t2 as a reference on each test set (not trained, so no direction).

## Reporting
- The primary set is the main result whatever it shows; S1 to S3 are reported next to it.
- Every result is reported, including non-significant ones and those where TabPFN loses.
- The test sets are not used for tuning, feature selection, thresholds or recalibration.
