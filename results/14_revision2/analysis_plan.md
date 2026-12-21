# Revision 2 analysis plan (post hoc), fixed before any model of this part is trained

Written on 2026-12-21, before any model of this part was trained and before any result of this part was seen. Every
analysis here is **post hoc**: the test sets have been used before. Every table carries `analysis = "post hoc"`. This
file is not changed after results are seen; a needed change is added as a dated note with its reason at the end.

Scripts: `notebooks/14_revision2_1_leakage_test.py`, `notebooks/14_revision2_2_size_matched.py`,
`notebooks/14_revision2_3_utility.py` (commands `check`, `fit-cpu`, `fit-tabpfn` and `analyze` where they apply).
Outputs: `results/14_revision2/`. New checkpoints: `results/checkpoints/revision2/` (no existing result or checkpoint
is overwritten).

## Common rules

- The test sets are never used for tuning, feature selection, thresholds or recalibration.
- Tuning: Optuna TPE, 30 trials (TabPFN too), inner 3-fold, log loss, seed 42, through `R.fit_final` /
  `M.train_predict` (all learned preprocessing, the per-fold `Cleaner` and the decision rule come from the training
  data only).
- Inference: paired bootstrap on the same test people, **10,000 resamples, seed 0**, 95% percentile CI, p from
  `R.bootstrap_p` (smallest possible p = 1/10,001). Resamples are drawn as in `R.paired_bootstrap` (same generator,
  same rule that skips a draw without every class: three classes for t1, two for t2). Within one analysis, all
  prediction vectors on the same test set are scored on the **same** resample indices, so every difference, mean and
  spread below is computed per resample from the same draws. Metrics come from `E.ranking_metrics`.
- Holm correction within the families named below (`R.holm_by`). Differences are computed from unrounded values.
- A difference without a significant test is not evidence of equivalence and is never described that way.
- Saved for every fit: test predictions (`.csv.gz`), final parameters, decision rule, kept features, seconds.

## Experiment 1 (highest priority). Leakage effect on the held-out Shanghai test set

**Question.** The +0.100 to +0.112 macro AUROC from the two label-derived columns was measured only in development
cross-validation with default LR and XGBoost (`results/02_preprocessing/leakage_ablation_tests.csv`). Does it hold
on the locked test set, for all four tuned final models, and is it larger than the spread between the clean models?

**Data.** Shanghai dev (4,111) and test (1,762). The leaked columns are not in `data/processed/dataset.csv`; they are
merged from `D.load_raw()` by `NO` (one to one checked with `validate="one_to_one"`) and coded exactly as in the
leakage ablation of `notebooks/02_preprocessing.ipynb` cell 14: `VAR00001` raw (values 1 / 9), `ThalussemiaAND` raw
(0 / 1, blanks stay missing), `FPG` and `PG2h` raw (mmol/L). No other recoding.

**Feature sets** (t1 and t2):

| set | columns | status |
|---|---|---|
| `clean` | f2 | saved final predictions (`results/08_final_evaluation/test_predictions.csv.gz`), not refitted |
| `thal` | f2 + `ThalussemiaAND` | new |
| `var` | f2 + `VAR00001` | new |
| `both` | f2 + both | new |
| `glucose` | f2 + `FPG` + `PG2h` | new; upper reference only, not part of the main claim |

**Models.** LR, RF, XGBoost, TabPFN, each with its final imbalance strategy from
`results/08_final_evaluation/final_params.csv` (t1: LR i0, RF i1, XGBoost i0, TabPFN i0; t2: LR i0, RF i0,
XGBoost i1, TabPFN i0), tuned and fitted on the whole dev set, test predicted once:
2 tasks x 4 models x 4 new sets = **32 fits** (8 TabPFN). Run ids: `<final run id>__<set>`; checkpoints in
`results/checkpoints/revision2/leakage/`.

**Checks before training (done, development and test separately; reproduced by the `check` command into
`e1_leak_check.csv`).**

- Merge: 4,111 / 4,111 dev and 1,762 / 1,762 test rows matched one to one; `NO` is unique in the raw file.
- `VAR00001`: no missing values. Value 9 in 438 dev people (10.7%) and 157 test people (8.9%). **Every 9 has
  abnormal glucose in both periods** (dev: 0 NGR, 353 prediabetes, 85 DM; test: 0 NGR, 131 prediabetes, 26 DM).
  It is 9 only when FPG >= 6.1, but not always then: of people with FPG >= 6.1, 438 / 653 (67%) in dev and 157 / 209
  (75%) in test have a 9. The column behaves the same way in the two periods.
- `ThalussemiaAND`: 0.17% missing in dev (7 people, all prediabetes) and 0.11% in test (2 people, both prediabetes).
  Value 1 in 315 dev people (7.7%: 1 NGR, 245 prediabetes, 69 DM) and in 54 test people (3.1%: 1 NGR, 45
  prediabetes, 8 DM).
  **It behaves differently in the two periods.** Among people with abnormal glucose it flags 28.8% in dev
  (314 / 1,091) and 15.7% in test (53 / 338), because MCV < 80 fL is less common in the test period (26.0% vs 18.9%
  of all people). Whether this is a laboratory drift over the survey dates (A4 corrected all labs by day, but did
  not test MCV alone) or a change in the people examined is not established here. Its gain on the test set
  is therefore expected to be smaller than in development. This is a property of the column, not of the models, and
  is reported as such. A smaller test gain from `ThalussemiaAND` does not mean that this column is harmless: a model
  trained with it relies on a flag whose prevalence depends on the measurement period.
- `Cleaner` (fixed rules, checked on the dev data, to be confirmed from `features_kept`): both columns pass the
  missing-share and binary-minority rules (minority 438 and 315 >= 10). After fitting, `features_kept` of all 32 fits
  is checked for the added columns. **If the `Cleaner` drops one, this is reported, the rule is not switched off,
  and the options are shown to the user before any analysis of that set.**

**Analysis.**

1. **Leaked minus clean, per model**, paired bootstrap on the test set. t1: macro AUROC, DM AUROC (one vs rest),
   prediabetes AUROC (one vs rest), DM AUPRC. t2: AUROC, AUPRC. Holm family: the four models within each task,
   feature set and metric. `glucose` is reported in the same way, in its own families, labelled "upper reference".
2. **Direct test of the main claim** (t1 macro AUROC). In each resample b:
   - a_c(b) = mean over the four models of [AUROC(model with leaked column c) - AUROC(clean model)], for c = `thal`
     and c = `var` (primary) and c = `both` (secondary);
   - s(b) = spread of the clean models = max - min of the four clean AUROCs in that resample;
   - d_c(b) = a_c(b) - s(b).
   Report the point estimates on the full test set, percentile CIs and `R.bootstrap_p` for a_c and d_c, and the CI of
   s. The main claim is supported on the test set for column c if the CI of d_c lies above 0. Holm over the two
   primary columns for d_c; `both` is reported without correction. **Bias statement:** the max - min of four noisy
   AUROCs is biased upwards under resampling (sampling noise inflates the range even when the true AUROCs are equal),
   so s(b) overstates the true model spread and the test of d_c > 0 is conservative.
3. **Ranking** of the four models by t1 macro AUROC and t2 AUROC in each feature set (point estimates), plus the share
   of resamples in which each model ranks first (descriptive, no test).
4. **Single-feature AUROC of each leaked column on the development set**, with the audit rule of
   `notebooks/01_eda.ipynb` (cell 16): missing values filled with the dev median, AUROC = max(a, 1 - a), targets t2
   (DM vs rest) and t3 (abnormal vs NGR), screening threshold 0.75. Report whether the rule would have flagged
   each column alone. No test-set data are used here.

## Experiment 2. Cross-dataset transfer with equal training size

**Question.** The Shanghai dev set has 4,111 people and NHANES 7,714, so the Part D transfer result mixes population
with sample size.

**Design.** Harmonised data, primary feature sets (f1 = 9 features, f2 = 39), i0, and the Part D code
(`harmonised_data`, `shared_settings`, the same `train_predict` call as `fit_one`). Five subsamples of 4,111 people
from the NHANES harmonised dev set with **exactly the Shanghai dev class counts** (3,020 NGR, 852 prediabetes,
239 DM), drawn without replacement within each class with `numpy.random.default_rng(s).choice`, s = 0 to 4 (rows
kept in their original order). Each subsample is tuned and fitted for every model:
5 seeds x 2 feature sets x 2 tasks x 4 models = **80 fits** (20 TabPFN), each scored on **both** test sets.
Checkpoints: `results/checkpoints/revision2/size_matched/`. The Shanghai-trained models (4,111 people) are the saved
Part D fits (`results/checkpoints/revision/cross_dataset/train_shanghai/`), not refitted.

**Training sets.** Shanghai dev and every NHANES subsample: 3,020 NGR / 852 prediabetes / 239 DM (4,111), so size
and case numbers match (counts reported per seed). As a result the training prevalence of the NHANES models changes
(DM 5.8% instead of 8.2%, prediabetes 20.7% instead of 21.5%). This mainly affects the decision thresholds and the
calibration of these models, not AUROC, which depends only on the ranking.

**Analysis** (AUROC, macro for t1, is the primary metric; nothing else is tested):
- Shanghai test set: external - internal = mean over seeds of [AUROC(NHANES-4,111 model, seed s) - AUROC(Shanghai
  model)].
- NHANES test set: external - internal = mean over seeds of [AUROC(Shanghai model) - AUROC(NHANES-4,111 model, seed
  s)].
- In each resample the difference is averaged over the five seeds; percentile CI and `R.bootstrap_p` of that mean.
  The SD over seeds of the five point differences is reported beside it (it shows the variation from subsampling
  and tuning; it is not part of the test).
- Holm family: the four models within each test set, task and feature set (as in Part D). 32 differences.
- The original Part D differences (7,714 NHANES people) are shown beside the new ones, both as published (1,000
  resamples) and recomputed with the same 10,000 resamples, seed 0, so that the count of Holm-significant differences
  out of 32 is compared on the same footing. The published count is 25 of 32.

## Experiment 3. Practical value for choosing whom to test (no training)

**Data.** Saved t2 f2 test predictions: Shanghai (`results/08_final_evaluation/test_predictions.csv.gz`: LR i0,
RF i0, XGBoost i1, TabPFN i0; 69 DM of 1,762) and NHANES (`results/09_nhanes/08_final_evaluation/...`: all i0; 275 DM
of 3,717), plus the CDRS run `t2__cdrs__cdrs__i0__default` (points / 51, a monotone transform of the points; 43
distinct values in Shanghai and 50 in NHANES).

1. **Fixed testing capacity.** Flag the top q = 10%, 20% and 30% by score, k = round(q x n). Ties at the cut-off are
   handled by the expected value under random tie-breaking: people above the cut-off count fully, and the tied group
   at the cut-off counts with weight (k - n_above) / n_tied (applied to every score; it matters mainly for CDRS).
   Report, with bootstrap CIs: sensitivity (expected TP / cases), precision (expected TP / k), people tested per case
   found (1 / precision) and cases found per 1,000 people screened (1,000 x expected TP / n). **Comparison:** model -
   CDRS sensitivity at 20% capacity, paired bootstrap, Holm over the four models within each dataset.
2. **Decision curve.** Net benefit = TP / n - FP / n x pt / (1 - pt) for LR, RF, XGBoost and TabPFN at threshold
   probabilities pt = 2% to 20% in steps of 1%, against "test everyone" (prevalence - (1 - prevalence) x pt / (1 - pt))
   and "test nobody" (0). 5% and 10% are highlighted, with bootstrap CIs of net benefit and of the difference to
   "test everyone" at these two thresholds (descriptive, no Holm). CDRS is left out because its points are not
   probabilities. Raw probabilities, no recalibration. The A3 calibration results are cited where they matter:
   Shanghai t2 XGBoost was trained with oversampling (i1), so its probabilities are shifted by design (calibration
   slope 0.53, CI 0.41 to 0.66) and its net benefit is read with that in mind; Shanghai TabPFN and three NHANES
   models have slopes below 1 (A3).
3. **Figure.** One figure in the style of `src/plots.py` (colours `P.MODEL_COLORS`, `P.setup()`), two panels
   (Shanghai, NHANES) of net benefit vs threshold, with "test everyone" and "test nobody", 5% and 10% marked; full
   page width (about 7.2 in), saved as PDF and PNG.

## Independent check

At least eight headline numbers (for example: two leaked-minus-clean AUROCs, one clean t1 macro AUROC, one
size-matched AUROC per test set, two capacity sensitivities, one net benefit) are recomputed with scikit-learn
directly from the saved predictions, without `src/evaluation.py`; the differences are tabulated.

## Runtime estimate

From the Part D per-fit times (`d_fits.csv`): Experiment 1 about 45 CPU-minutes plus about 30 GPU-minutes;
Experiment 2 about 2.5 CPU-hours plus about 1.5 GPU-hours; about 5 hours if run one after another, about 2 to 3
hours with 14 CPU jobs in parallel. Bootstrap analyses add under an hour. Below the 12-hour limit.

## Notes (dated)

- 2026-12-21, before the plan was committed and before any training: Experiment 2 subsamples changed from
  stratification on y3 at NHANES proportions to exactly the Shanghai dev class counts (3,020 / 852 / 239), at the
  user's request, so that training size and case numbers both match. The case-count limitation note was removed; the
  change in training prevalence (thresholds and calibration, not AUROC) is stated instead. AUROC is the primary
  metric.
