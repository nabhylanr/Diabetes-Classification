# Revision experiments: summary

All analyses in this file were added after the first test results were known and are **post hoc**. Branch
`feat/revision-experiments`; scripts `notebooks/13_revision_*.py`; tables in `results/13_revision/`; new checkpoints
in `results/checkpoints/revision/` (not in git). Seeds, metrics and configurations were fixed before each result was
seen and were not changed afterwards. The test sets were not used for tuning, feature selection, thresholds or
recalibration.

Bootstrap p values are (count + 1) / (B + 1), where count = 2 x min(resamples with a difference <= 0, resamples with
a difference >= 0) and B = resamples used, so no bootstrap p is 0; with B = 1,000 the smallest is 1/1001, written
p < 0.001 (`notebooks/13_revision_E_bootstrap_p.py`; changed after the audit, diffs and CIs unchanged).

Datasets: the "Shanghai" data is a dataset released by a Shanghai hospital, recruitment site to be confirmed (the data
dictionary mentions the Jinuo ethnic group); NHANES 2005-2016 (dev 2005-2012, test 2013-2016).

## Step 0. Setup (post hoc)

Hardware: 12th Gen Intel(R) Core(TM) i7-12700K, 12 cores / 20 threads, 31.7 GB RAM,
NVIDIA GeForce RTX 3060 (12.0 GB). Library versions match the paper: Python 3.12.2, XGBoost 3.4.1,
tabpfn 10.2.0, scikit-learn 1.9.1, Optuna 5.1.0 (`environment.txt`). TabPFN v3.5 ran on the
gpu. The saved test probabilities reproduce the paper's t1 f2 macro AUROC (`step0_sanity_check.csv`):

| dataset | model | recomputed t1 f2 macro AUROC | paper |
|---|---|---|---|
| Shanghai | LR | 0.690 | 0.690 |
| Shanghai | TabPFN | 0.693 | 0.693 |
| NHANES | LR | 0.747 | 0.747 |
| NHANES | TabPFN | 0.776 | 0.776 |

## A1. NHANES LR without class weights (post hoc)

The final t1 f2 LR, RF and XGBoost were refitted without class weights (i0) on the whole NHANES dev set (30 trials,
seed 42, as in notebook 09). The LR i0 values reproduce the paper (`A1_nhanes_lr_i0/a1_paper_check.csv`):

| NHANES t1 f2 LR i0 | paper | reproduced (95% CI) |
|---|---|---|
| macro AUROC | 0.769 | 0.769 (0.755 to 0.783) |
| prediabetes AUROC | 0.717 | 0.717 (0.701 to 0.735) |
| macro F1 (tuned rule) | 0.489 | 0.489 (0.469 to 0.509) |

TabPFN (saved predictions) against each comparator; the planned comparators use class weights (i3), the post hoc ones
do not. Paired bootstrap, 1,000 resamples; Holm within each family (`a1_tabpfn_vs_comparators.csv`):

| comparison | macro AUROC diff (95% CI) | p_holm | prediabetes AUROC diff | DM AUROC diff, DeLong | DeLong p |
|---|---|---|---|---|---|
| TabPFN - LR i3 (planned) | +0.028 (+0.021 to +0.036) | 0.003 | +0.067 (+0.049 to +0.083) | +0.014 (+0.005 to +0.023) | 0.003 |
| TabPFN - RF i3 (planned) | +0.025 (+0.018 to +0.032) | 0.003 | +0.037 (+0.024 to +0.048) | +0.018 (+0.006 to +0.030) | 0.003 |
| TabPFN - XGBoost i3 (planned) | +0.022 (+0.016 to +0.028) | 0.003 | +0.029 (+0.018 to +0.040) | +0.020 (+0.009 to +0.031) | < 0.001 |
| TabPFN - LR i0 (post hoc) | +0.007 (+0.003 to +0.011) | 0.003 | +0.009 (+0.003 to +0.015) | +0.008 (+0.001 to +0.015) | 0.035 |
| TabPFN - RF i0 (post hoc) | +0.017 (+0.011 to +0.023) | 0.003 | +0.018 (+0.009 to +0.026) | +0.016 (+0.005 to +0.028) | 0.004 |
| TabPFN - XGBoost i0 (post hoc) | +0.012 (+0.008 to +0.017) | 0.003 | +0.015 (+0.008 to +0.022) | +0.012 (+0.003 to +0.021) | 0.006 |

The difference between TabPFN and LR without class weights is +0.007 (95% CI 0.003 to
0.011): statistically significant but small, and post hoc. It is about a quarter of the difference to the
planned LR with class weights (+0.028). Both comparators are kept: LR i3 is the planned one, LR i0 is post
hoc.

## A2. Test metrics missing from the paper (post hoc)

Decision metrics use the rule chosen on the development data. Values already in `test_metrics_ci.csv` were reused;
the rest were computed with the same bootstrap resamples (`A2_test_metrics/`). AUPRC baselines are the test-set
prevalence. AUPRC and Brier are compared only within the same test set. Confusion matrices (counts and % of each
true class): `a2_confusion_matrices.csv`.

**t1 (three classes, f2)**

| dataset | model | macro AUROC | DM AUPRC | DM AUPRC baseline | prediabetes AUPRC | prediabetes baseline | Brier | DM sens. at 80% spec. | DM recall | macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Shanghai | LR i0 | 0.690 (0.659 to 0.722) | 0.284 (0.183 to 0.397) | 0.039 | 0.221 (0.188 to 0.273) | 0.153 | 0.310 (0.287 to 0.334) | 0.594 (0.470 to 0.719) | 0.261 (0.164 to 0.367) | 0.460 (0.420 to 0.500) |
| Shanghai | RF i1 | 0.688 (0.659 to 0.719) | 0.257 (0.165 to 0.381) | 0.039 | 0.218 (0.187 to 0.260) | 0.153 | 0.333 (0.315 to 0.351) | 0.594 (0.479 to 0.702) | 0.261 (0.157 to 0.373) | 0.465 (0.425 to 0.506) |
| Shanghai | TabPFN i0 | 0.693 (0.662 to 0.725) | 0.252 (0.162 to 0.365) | 0.039 | 0.224 (0.192 to 0.269) | 0.153 | 0.312 (0.289 to 0.336) | 0.652 (0.500 to 0.753) | 0.319 (0.212 to 0.431) | 0.454 (0.417 to 0.491) |
| Shanghai | XGBoost i0 | 0.686 (0.656 to 0.719) | 0.270 (0.173 to 0.391) | 0.039 | 0.204 (0.176 to 0.243) | 0.153 | 0.315 (0.292 to 0.338) | 0.638 (0.514 to 0.741) | 0.275 (0.179 to 0.386) | 0.447 (0.412 to 0.486) |
| NHANES | LR i0 (post hoc) | 0.769 (0.755 to 0.783) | 0.249 (0.209 to 0.300) | 0.074 | 0.385 (0.357 to 0.416) | 0.230 | 0.389 (0.374 to 0.403) | 0.615 (0.556 to 0.678) | 0.353 (0.295 to 0.410) | 0.489 (0.469 to 0.509) |
| NHANES | LR i3 | 0.747 (0.734 to 0.762) | 0.241 (0.201 to 0.290) | 0.074 | 0.322 (0.297 to 0.350) | 0.230 | 0.504 (0.490 to 0.516) | 0.615 (0.555 to 0.680) | 0.251 (0.201 to 0.304) | 0.491 (0.471 to 0.512) |
| NHANES | RF i0 (post hoc) | 0.759 (0.746 to 0.773) | 0.248 (0.207 to 0.294) | 0.074 | 0.386 (0.357 to 0.417) | 0.230 | 0.393 (0.379 to 0.407) | 0.604 (0.548 to 0.671) | 0.342 (0.292 to 0.396) | 0.483 (0.463 to 0.503) |
| NHANES | RF i3 | 0.751 (0.736 to 0.766) | 0.230 (0.195 to 0.276) | 0.074 | 0.348 (0.321 to 0.376) | 0.230 | 0.430 (0.419 to 0.440) | 0.640 (0.580 to 0.693) | 0.316 (0.263 to 0.370) | 0.475 (0.454 to 0.493) |
| NHANES | TabPFN i0 | 0.776 (0.763 to 0.790) | 0.271 (0.228 to 0.325) | 0.074 | 0.400 (0.370 to 0.431) | 0.230 | 0.385 (0.370 to 0.399) | 0.633 (0.578 to 0.698) | 0.240 (0.192 to 0.291) | 0.500 (0.479 to 0.521) |
| NHANES | XGBoost i0 (post hoc) | 0.764 (0.750 to 0.778) | 0.250 (0.210 to 0.301) | 0.074 | 0.381 (0.351 to 0.412) | 0.230 | 0.392 (0.377 to 0.406) | 0.636 (0.577 to 0.696) | 0.265 (0.215 to 0.315) | 0.482 (0.461 to 0.503) |
| NHANES | XGBoost i3 | 0.754 (0.740 to 0.769) | 0.239 (0.198 to 0.289) | 0.074 | 0.358 (0.330 to 0.390) | 0.230 | 0.414 (0.400 to 0.428) | 0.604 (0.535 to 0.668) | 0.265 (0.213 to 0.316) | 0.476 (0.456 to 0.497) |

**t2 (DM vs rest, f2)**

| dataset | model | AUROC | AUPRC | AUPRC baseline | Brier | sens. at 80% spec. | recall | precision | NPV |
|---|---|---|---|---|---|---|---|---|---|
| Shanghai | CDRS i0 | 0.712 (0.652 to 0.775) | 0.089 (0.063 to 0.142) | 0.039 | 0.126 (0.120 to 0.132) | 0.435 (0.323 to 0.563) | 0.188 (0.099 to 0.282) | 0.101 (0.050 to 0.153) | 0.966 (0.957 to 0.974) |
| Shanghai | LR i0 | 0.788 (0.736 to 0.837) | 0.276 (0.180 to 0.389) | 0.039 | 0.033 (0.026 to 0.041) | 0.507 (0.403 to 0.641) | 0.261 (0.164 to 0.367) | 0.360 (0.238 to 0.500) | 0.970 (0.962 to 0.978) |
| Shanghai | RF i0 | 0.753 (0.688 to 0.815) | 0.260 (0.171 to 0.370) | 0.039 | 0.035 (0.028 to 0.042) | 0.580 (0.462 to 0.690) | 0.377 (0.265 to 0.493) | 0.200 (0.135 to 0.270) | 0.974 (0.966 to 0.981) |
| Shanghai | TabPFN i0 | 0.790 (0.739 to 0.841) | 0.256 (0.165 to 0.371) | 0.039 | 0.034 (0.028 to 0.042) | 0.609 (0.478 to 0.708) | 0.304 (0.200 to 0.415) | 0.239 (0.154 to 0.329) | 0.971 (0.963 to 0.979) |
| Shanghai | XGBoost i1 | 0.738 (0.675 to 0.800) | 0.239 (0.150 to 0.356) | 0.039 | 0.037 (0.030 to 0.045) | 0.522 (0.405 to 0.636) | 0.275 (0.173 to 0.391) | 0.235 (0.143 to 0.333) | 0.970 (0.962 to 0.978) |
| NHANES | CDRS i0 | 0.748 (0.720 to 0.776) | 0.173 (0.143 to 0.209) | 0.074 | 0.305 (0.298 to 0.312) | 0.469 (0.371 to 0.523) | 0.375 (0.317 to 0.433) | 0.179 (0.145 to 0.211) | 0.945 (0.938 to 0.953) |
| NHANES | LR i0 | 0.803 (0.780 to 0.826) | 0.250 (0.209 to 0.300) | 0.074 | 0.063 (0.057 to 0.068) | 0.640 (0.577 to 0.695) | 0.473 (0.416 to 0.530) | 0.254 (0.220 to 0.293) | 0.955 (0.948 to 0.961) |
| NHANES | RF i0 | 0.784 (0.758 to 0.811) | 0.232 (0.194 to 0.280) | 0.074 | 0.063 (0.057 to 0.068) | 0.571 (0.517 to 0.632) | 0.309 (0.260 to 0.366) | 0.278 (0.232 to 0.330) | 0.944 (0.937 to 0.952) |
| NHANES | TabPFN i0 | 0.809 (0.787 to 0.832) | 0.262 (0.219 to 0.312) | 0.074 | 0.062 (0.056 to 0.067) | 0.647 (0.583 to 0.701) | 0.316 (0.264 to 0.371) | 0.270 (0.224 to 0.318) | 0.945 (0.937 to 0.952) |
| NHANES | XGBoost i0 | 0.802 (0.779 to 0.826) | 0.268 (0.222 to 0.321) | 0.074 | 0.061 (0.056 to 0.067) | 0.622 (0.563 to 0.691) | 0.236 (0.188 to 0.283) | 0.317 (0.257 to 0.382) | 0.940 (0.933 to 0.948) |

**Brier score against a predictor that always outputs the dev-set prevalence** (paired bootstrap of model minus
constant; negative = better; `a2_brier_vs_constant.csv`):

| dataset | task | model | Brier model | Brier constant | model - constant (95% CI) | reading |
|---|---|---|---|---|---|---|
| NHANES | t1 | LR i3 | 0.504 | 0.458 | +0.046 (+0.029 to +0.064) | worse than constant |
| NHANES | t1 | RF i3 | 0.430 | 0.458 | -0.028 (-0.041 to -0.014) | better than constant |
| NHANES | t1 | TabPFN i0 | 0.385 | 0.458 | -0.073 (-0.083 to -0.063) | better than constant |
| NHANES | t1 | XGBoost i3 | 0.414 | 0.458 | -0.043 (-0.057 to -0.030) | better than constant |
| NHANES | t1 | LR i0 (post hoc) | 0.389 | 0.458 | -0.069 (-0.079 to -0.058) | better than constant |
| NHANES | t1 | RF i0 (post hoc) | 0.393 | 0.458 | -0.064 (-0.073 to -0.056) | better than constant |
| NHANES | t1 | XGBoost i0 (post hoc) | 0.392 | 0.458 | -0.066 (-0.076 to -0.056) | better than constant |
| NHANES | t2 | LR i0 | 0.063 | 0.069 | -0.006 (-0.009 to -0.003) | better than constant |
| NHANES | t2 | RF i0 | 0.063 | 0.069 | -0.006 (-0.008 to -0.004) | better than constant |
| NHANES | t2 | TabPFN i0 | 0.062 | 0.069 | -0.007 (-0.010 to -0.004) | better than constant |
| NHANES | t2 | XGBoost i0 | 0.061 | 0.069 | -0.007 (-0.010 to -0.005) | better than constant |
| Shanghai | t1 | RF i1 | 0.333 | 0.331 | +0.002 (-0.009 to +0.011) | not distinguishable from constant |
| Shanghai | t1 | TabPFN i0 | 0.312 | 0.331 | -0.019 (-0.030 to -0.010) | better than constant |
| Shanghai | t1 | LR i0 (post hoc) | 0.310 | 0.331 | -0.021 (-0.031 to -0.012) | better than constant |
| Shanghai | t1 | XGBoost i0 (post hoc) | 0.315 | 0.331 | -0.016 (-0.027 to -0.007) | better than constant |
| Shanghai | t2 | LR i0 | 0.033 | 0.038 | -0.005 (-0.008 to -0.002) | better than constant |
| Shanghai | t2 | RF i0 | 0.035 | 0.038 | -0.003 (-0.006 to -0.001) | better than constant |
| Shanghai | t2 | TabPFN i0 | 0.034 | 0.038 | -0.004 (-0.007 to -0.000) | better than constant |
| Shanghai | t2 | XGBoost i1 | 0.037 | 0.038 | -0.001 (-0.005 to +0.004) | not distinguishable from constant |

Every model ranks DM cases well above their prevalence, but DM recall under the chosen rule stays low in t1. In
NHANES t1, TabPFN has a lower DM recall than LR without class weights (0.240 vs 0.353) despite its
higher macro AUROC (0.776 vs 0.769): a better ranking does not by itself give more DM cases found
under the chosen rule. On the
Brier score most models beat the constant predictor; Shanghai t1 RF i1, Shanghai t2 XGBoost i1 cannot be distinguished from it, and NHANES t1 LR i3 is
worse than it.

## A3. Calibration (post hoc)

Raw probabilities, before the decision-rule weights; one vs rest per class; 1,000 bootstrap resamples. Ideal slope 1,
ideal intercept 0. `*` = the 95% CI excludes the ideal value. Models trained with class weights or oversampling are
marked "shifted by design". Plots: `A3_calibration/figures/` (5 quantile bins for Shanghai, 10 for NHANES, Wilson
intervals). Full table with the class NGR: `a3_calibration_slope_intercept.csv`.

| dataset | task | model | DM slope | DM intercept | prediabetes slope | prediabetes intercept |
|---|---|---|---|---|---|---|
| Shanghai | t1 | LR i0 | 0.99 (0.81 to 1.19) | -0.13 (-0.40 to 0.10) | 0.58 (0.38 to 0.80)* | -0.23 (-0.38 to -0.09)* |
| Shanghai | t1 | RF i1 [shifted by design] | 1.14 (0.86 to 1.48) | -0.58 (-0.83 to -0.35)* | 0.85 (0.57 to 1.15) | -0.62 (-0.76 to -0.49)* |
| Shanghai | t1 | TabPFN i0 | 0.79 (0.61 to 0.99)* | -0.27 (-0.55 to -0.03)* | 0.62 (0.44 to 0.84)* | -0.22 (-0.36 to -0.08)* |
| Shanghai | t1 | XGBoost i0 | 0.97 (0.78 to 1.18) | -0.23 (-0.49 to 0.01) | 0.54 (0.35 to 0.74)* | -0.24 (-0.39 to -0.10)* |
| Shanghai | t2 | LR i0 | 0.92 (0.76 to 1.11) | -0.19 (-0.46 to 0.05) |  |  |
| Shanghai | t2 | RF i0 | 0.92 (0.67 to 1.20) | -0.38 (-0.64 to -0.16)* |  |  |
| Shanghai | t2 | TabPFN i0 | 0.80 (0.64 to 0.99)* | -0.34 (-0.60 to -0.09)* |  |  |
| Shanghai | t2 | XGBoost i1 [shifted by design] | 0.53 (0.41 to 0.66)* | -0.32 (-0.65 to -0.02)* |  |  |
| NHANES | t1 | LR i3 [shifted by design] | 0.89 (0.78 to 1.02) | -1.54 (-1.66 to -1.41)* | 0.99 (0.87 to 1.13) | -0.47 (-0.55 to -0.39)* |
| NHANES | t1 | RF i3 [shifted by design] | 1.08 (0.94 to 1.24) | -0.68 (-0.81 to -0.57)* | 1.12 (0.97 to 1.29) | -0.44 (-0.52 to -0.37)* |
| NHANES | t1 | TabPFN i0 | 0.82 (0.73 to 0.94)* | -0.12 (-0.25 to 0.01) | 0.92 (0.82 to 1.02) | 0.07 (-0.02 to 0.15) |
| NHANES | t1 | XGBoost i3 [shifted by design] | 0.72 (0.64 to 0.81)* | -0.34 (-0.48 to -0.21)* | 0.68 (0.61 to 0.77)* | -0.27 (-0.36 to -0.19)* |
| NHANES | t1 | LR i0 (post hoc) | 0.84 (0.74 to 0.95)* | -0.07 (-0.20 to 0.06) | 0.84 (0.76 to 0.93)* | 0.05 (-0.04 to 0.13) |
| NHANES | t1 | RF i0 (post hoc) | 1.09 (0.93 to 1.26) | -0.07 (-0.20 to 0.04) | 0.91 (0.81 to 1.03) | 0.09 (-0.00 to 0.16) |
| NHANES | t1 | XGBoost i0 (post hoc) | 0.86 (0.76 to 0.97)* | -0.03 (-0.16 to 0.09) | 0.82 (0.73 to 0.91)* | 0.10 (0.01 to 0.18)* |
| NHANES | t2 | LR i0 | 0.82 (0.73 to 0.93)* | -0.10 (-0.23 to 0.04) |  |  |
| NHANES | t2 | RF i0 | 0.84 (0.72 to 0.99)* | -0.13 (-0.26 to -0.01)* |  |  |
| NHANES | t2 | TabPFN i0 | 0.81 (0.71 to 0.91)* | -0.09 (-0.22 to 0.04) |  |  |
| NHANES | t2 | XGBoost i0 | 0.90 (0.80 to 1.01) | -0.01 (-0.13 to 0.12) |  |  |

A slope below 1 is read as "predictions too extreme" only where its CI excludes 1 (16 of the DM and
prediabetes slopes). For DM, 9 of 19 slopes
are consistent with 1, among them Shanghai t1 LR. The class-weighted NHANES models overestimate DM risk on average, as
expected from the weights.

## A4. Daily laboratory correction in Shanghai (post hoc)

Each of 49 non-binary laboratory values had the median of its examination day subtracted, with medians computed
within dev and within test separately and without labels (HbsAg and HCVAb are 0/1 and were left as they are). The
final t1 f2 LR was refitted (`A4_daily_lab_correction/`).

| quantity | paper | reproduced |
|---|---|---|
| macro AUROC before | 0.690 | 0.690 |
| macro AUROC after | 0.700 | 0.700 |
| difference (95% CI) | 0.010 (0.001 to 0.019) | +0.011 (+0.001 to +0.020) |

The paper's difference and upper bound differ in the third decimal only (consistent with truncation, or with
subtracting rounded AUROCs); the reproduced values are used. DM-vs-rest AUROC moved the other way: -0.008 (-0.021 to +0.004) (DeLong).

## A5. Differences recomputed from unrounded values (post hoc)

Every difference stated in `notebooks/result.md` (the results notes the paper is built on) and every test comparison
was recomputed from unrounded values (`A5_corrections/a5_difference_audit.csv`). The manuscript itself is not in the
repository, so differences that appear only in the manuscript still need the same check. Differences whose third
decimal changes, or whose stated value differs from the unrounded value:

| difference | stated | unrounded | from rounded values |
|---|---|---|---|
| NHANES LR i0 - i3 (dev, t1, default) | 0.017 | 0.020 | 0.020 |
| NHANES RF i0 - i3 (dev, t1, default) |  | 0.001 | 0.002 |
| Shanghai threshold gain F1 LR (dev, t1, default i0) |  | 0.054 | 0.055 |
| NHANES threshold gain F1 LR (dev, t1, default i0) |  | 0.059 | 0.058 |
| Shanghai test t1 RF - LR (macro AUROC) |  | -0.001 | -0.002 |
| Shanghai test t1 XGBoost - LR (macro AUROC) |  | -0.003 | -0.004 |
| NHANES test t1 RF - LR (macro AUROC) |  | 0.003 | 0.004 |
| NHANES test t1 TabPFN - LR (macro AUROC) | 0.029 | 0.028 | 0.029 |
| Shanghai test t1 LR day-corrected - uncorrected (macro AUROC) | 0.010 | 0.011 | 0.010 |

Claim that removing class weights changed RF and XGBoost (NHANES t1) by less than 0.010
(`a5_class_weight_check.csv`):

| setting | model | metric | i0 - i3 |
|---|---|---|---|
| test, final tuned models | RF | auroc | +0.008 (+0.003 to +0.013) |
| test, final tuned models | RF | auroc_pre | +0.019 (+0.009 to +0.029) |
| test, final tuned models | RF | auroc_dm | +0.002 (-0.007 to +0.010) |
| test, final tuned models | XGBoost | auroc | +0.009 (+0.005 to +0.014) |
| test, final tuned models | XGBoost | auroc_pre | +0.014 (+0.006 to +0.022) |
| test, final tuned models | XGBoost | auroc_dm | +0.008 (+0.001 to +0.016) |
| dev cv, default models (15 folds) | RF | auroc | +0.001 (p = 0.654) |
| dev cv, default models (15 folds) | XGBoost | auroc | +0.006 (p = 0.192) |

For macro AUROC the point estimates are below 0.010, but on the test set both gains are significantly above 0 and their
upper bounds exceed 0.010; the prediabetes AUROC gains exceed 0.010.

## B. Learning curves with tuned baselines (post hoc)

Same subsamples as notebooks 06 and 09 (repeat 0, 5 folds, subsample seeds 0, 1, 2, strata = t1), f2, i0. LR, RF and
XGBoost were tuned inside each subsample (30 Optuna trials, inner 3-fold cv, thresholds off). **TabPFN was run with
default settings while the baselines were tuned**, and TabPFN was not rerun: its results and the old default baselines
were read from the existing checkpoints. **All curves come from the development set** (validation folds), not the test
set. The 15 results per size come from overlapping subsamples, so they are summarised by mean, SD and wins, without a
t-test. Tuning failures: 0. DM cases per training subsample: Shanghai 6, 14, 29, 58, 116, 191; NHANES
8, 20, 41, 82, 164, 505 (n = 100, 250, 500, 1000, 2000, full). Mean (SD) AUROC per model and size: `b_auroc_table.csv`;
Fig. 2 redrawn with tuned baselines solid and default baselines dashed:
`B_learning_curves/figures/b_learning_curves_tuned_vs_default.png`.

**TabPFN - tuned LR** (mean difference, TabPFN wins / pairs)

|  | 100 | 250 | 500 | 1000 | 2000 | full |
|---|---|---|---|---|---|---|
| Shanghai t2 | +0.024 (11/15) | +0.021 (10/15) | +0.010 (11/15) | +0.022 (14/15) | +0.026 (15/15) | +0.032 (5/5) |
| Shanghai t1 | +0.010 (8/15) | +0.009 (10/15) | +0.010 (14/15) | +0.017 (15/15) | +0.016 (15/15) | +0.018 (5/5) |
| NHANES t2 | +0.020 (12/15) | +0.022 (14/15) | +0.016 (14/15) | +0.009 (15/15) | +0.008 (13/15) | +0.007 (4/5) |
| NHANES t1 | +0.013 (11/15) | +0.017 (14/15) | +0.012 (15/15) | +0.008 (14/15) | +0.006 (14/15) | +0.005 (5/5) |

**TabPFN - tuned RF** (mean difference, TabPFN wins / pairs)

|  | 100 | 250 | 500 | 1000 | 2000 | full |
|---|---|---|---|---|---|---|
| Shanghai t2 | +0.043 (11/15) | +0.016 (10/15) | +0.019 (11/15) | +0.017 (14/15) | +0.023 (14/15) | +0.020 (4/5) |
| Shanghai t1 | +0.019 (13/15) | +0.016 (15/15) | +0.017 (13/15) | +0.020 (12/15) | +0.017 (15/15) | +0.016 (5/5) |
| NHANES t2 | +0.027 (13/15) | +0.031 (14/15) | +0.020 (13/15) | +0.021 (15/15) | +0.020 (15/15) | +0.021 (5/5) |
| NHANES t1 | +0.028 (15/15) | +0.023 (15/15) | +0.020 (15/15) | +0.018 (15/15) | +0.018 (15/15) | +0.017 (5/5) |

**TabPFN - tuned XGBoost** (mean difference, TabPFN wins / pairs)

|  | 100 | 250 | 500 | 1000 | 2000 | full |
|---|---|---|---|---|---|---|
| Shanghai t2 | +0.111 (15/15) | +0.048 (13/15) | +0.016 (11/15) | +0.010 (12/15) | +0.013 (14/15) | +0.010 (4/5) |
| Shanghai t1 | +0.058 (14/15) | +0.026 (14/15) | +0.024 (15/15) | +0.016 (14/15) | +0.015 (15/15) | +0.016 (5/5) |
| NHANES t2 | +0.062 (12/15) | +0.043 (13/15) | +0.016 (14/15) | +0.018 (14/15) | +0.012 (14/15) | +0.012 (5/5) |
| NHANES t1 | +0.037 (15/15) | +0.027 (15/15) | +0.022 (15/15) | +0.015 (15/15) | +0.013 (15/15) | +0.011 (5/5) |

**TabPFN at n = 500 against LR at n = 2,000** (claim 3; paired by fold and seed):

|  | comparison | TabPFN n=500 | LR n=2000 | mean difference (SD) | TabPFN wins |
|---|---|---|---|---|---|
| NHANES t1 | TabPFN n=500 - LR tuned n=2000 | 0.786 | 0.795 | -0.009 (0.009) | 3/15 |
| NHANES t1 | TabPFN n=500 - LR default n=2000 | 0.786 | 0.786 | -0.000 (0.011) | 8/15 |
| NHANES t2 | TabPFN n=500 - LR tuned n=2000 | 0.824 | 0.840 | -0.016 (0.016) | 2/15 |
| NHANES t2 | TabPFN n=500 - LR default n=2000 | 0.824 | 0.830 | -0.006 (0.021) | 6/15 |
| Shanghai t1 | TabPFN n=500 - LR tuned n=2000 | 0.716 | 0.727 | -0.012 (0.018) | 4/15 |
| Shanghai t1 | TabPFN n=500 - LR default n=2000 | 0.716 | 0.711 | +0.005 (0.018) | 10/15 |
| Shanghai t2 | TabPFN n=500 - LR tuned n=2000 | 0.790 | 0.804 | -0.014 (0.032) | 4/15 |
| Shanghai t2 | TabPFN n=500 - LR default n=2000 | 0.790 | 0.778 | +0.011 (0.034) | 10/15 |

Tuning mostly helps LR at small sizes (t1 macro AUROC +0.062 in Shanghai and
+0.063 in NHANES at n = 100, +0.010 and
+0.002 at full size). Against tuned baselines TabPFN's mean stays above every baseline at
every size, but its lead over tuned LR is no longer largest at the smallest sizes, and at n = 100 in Shanghai t1 it
wins only 8 of 15 pairs. The full-size Shanghai t1 lead over tuned LR on the development
set (+0.018) was +0.003 on the test set (TabPFN - LR, final models).

## C. f1 vs f2 on the test set (post hoc)

Final f1 models were fitted on the whole dev set with the same budget (30 trials, TabPFN too) and the same imbalance
strategy as each model's final f2 configuration; for NHANES t1 also f1 with i0, paired with the i0 f2 models of A1.
f2 - f1 by paired bootstrap on the same people (1,000 resamples), Holm over the four models within each dataset, task
and metric (`C_f1_vs_f2/c_f2_minus_f1.csv`; f1 predictions `test_predictions_f1.csv.gz`).

|  | model | macro AUROC / AUROC | DM AUROC | prediabetes AUROC | DM AUPRC |
|---|---|---|---|---|---|
| Shanghai t1 | LR i0 | +0.013 (-0.005 to +0.030), p_holm 0.405 | +0.041 (+0.010 to +0.073), p_holm 0.044 | -0.008 (-0.029 to +0.015), p_holm 1.000 | +0.164 (+0.070 to +0.247), p_holm 0.009 |
| Shanghai t1 | RF i1 | +0.023 (+0.002 to +0.044), p_holm 0.132 | +0.008 (-0.029 to +0.044), p_holm 0.688 | +0.034 (+0.006 to +0.062), p_holm 0.076 | +0.112 (+0.020 to +0.213), p_holm 0.010 |
| Shanghai t1 | XGBoost i0 | +0.007 (-0.010 to +0.023), p_holm 0.463 | +0.023 (-0.008 to +0.054), p_holm 0.465 | -0.007 (-0.028 to +0.016), p_holm 1.000 | +0.143 (+0.054 to +0.234), p_holm 0.004 |
| Shanghai t2 | LR i0 | +0.029 (-0.000 to +0.059), p_holm 0.212 |  |  | +0.157 (+0.064 to +0.243), p_holm 0.012 |
| Shanghai t2 | RF i0 | -0.010 (-0.055 to +0.031), p_holm 1.000 |  |  | +0.135 (+0.047 to +0.219), p_holm 0.012 |
| Shanghai t2 | XGBoost i1 | +0.018 (-0.037 to +0.073), p_holm 1.000 |  |  | +0.125 (+0.027 to +0.227), p_holm 0.012 |
| Shanghai t1 | TabPFN i0 | +0.011 (-0.007 to +0.029), p_holm 0.405 | +0.019 (-0.014 to +0.052), p_holm 0.529 | +0.003 (-0.017 to +0.027), p_holm 1.000 | +0.126 (+0.039 to +0.220), p_holm 0.010 |
| Shanghai t2 | TabPFN i0 | +0.018 (-0.014 to +0.050), p_holm 0.920 |  |  | +0.128 (+0.034 to +0.218), p_holm 0.012 |
| NHANES t1 | LR i3 | +0.013 (+0.004 to +0.023), p_holm 0.004 | +0.020 (+0.004 to +0.038), p_holm 0.015 | -0.003 (-0.018 to +0.012), p_holm 0.692 | +0.041 (+0.005 to +0.077), p_holm 0.029 |
| NHANES t1 | RF i3 | +0.025 (+0.014 to +0.035), p_holm 0.004 | +0.041 (+0.023 to +0.060), p_holm 0.004 | +0.020 (+0.005 to +0.034), p_holm 0.022 | +0.051 (+0.016 to +0.088), p_holm 0.006 |
| NHANES t1 | XGBoost i3 | +0.030 (+0.020 to +0.040), p_holm 0.004 | +0.039 (+0.023 to +0.057), p_holm 0.004 | +0.026 (+0.011 to +0.040), p_holm 0.012 | +0.067 (+0.034 to +0.102), p_holm 0.004 |
| NHANES t2 | LR i0 | +0.023 (+0.006 to +0.040), p_holm 0.010 |  |  | +0.045 (+0.012 to +0.082), p_holm 0.011 |
| NHANES t2 | RF i0 | +0.025 (+0.005 to +0.047), p_holm 0.013 |  |  | +0.049 (+0.016 to +0.085), p_holm 0.010 |
| NHANES t2 | XGBoost i0 | +0.028 (+0.014 to +0.045), p_holm 0.004 |  |  | +0.072 (+0.035 to +0.110), p_holm 0.004 |
| NHANES t1 | TabPFN i0 | +0.022 (+0.015 to +0.031), p_holm 0.004 | +0.030 (+0.016 to +0.047), p_holm 0.004 | +0.016 (+0.006 to +0.025), p_holm 0.012 | +0.063 (+0.025 to +0.103), p_holm 0.004 |
| NHANES t2 | TabPFN i0 | +0.030 (+0.015 to +0.047), p_holm 0.004 |  |  | +0.062 (+0.028 to +0.103), p_holm 0.004 |
| NHANES t1 | LR i0 (post hoc) | +0.019 (+0.011 to +0.027), p_holm 0.003 | +0.024 (+0.008 to +0.041), p_holm 0.006 | +0.012 (+0.003 to +0.021), p_holm 0.022 | +0.048 (+0.015 to +0.085), p_holm 0.005 |
| NHANES t1 | RF i0 (post hoc) | +0.022 (+0.014 to +0.031), p_holm 0.003 | +0.029 (+0.013 to +0.046), p_holm 0.006 | +0.017 (+0.008 to +0.028), p_holm 0.003 | +0.063 (+0.029 to +0.098), p_holm 0.003 |
| NHANES t1 | XGBoost i0 (post hoc) | +0.019 (+0.011 to +0.028), p_holm 0.003 | +0.027 (+0.012 to +0.044), p_holm 0.003 | +0.013 (+0.003 to +0.023), p_holm 0.022 | +0.061 (+0.029 to +0.099), p_holm 0.003 |

**Shanghai DM AUPRC after excluding people with GGT > 200 U/L** (same models, evaluation subset only;
`c_ggt_check.csv`). The exclusion removes 41 of 1762 test people, including
11 of the 69 DM cases.

|  | model | all test (69 DM) | p_holm (all) | GGT <= 200 (58 DM) | p_holm (GGT <= 200) |
|---|---|---|---|---|---|
| t1 | LR i0 | +0.164 (+0.070 to +0.247) | 0.009 | +0.058 (+0.005 to +0.133) | 0.124 |
| t1 | RF i1 | +0.112 (+0.020 to +0.213) | 0.010 | +0.066 (-0.001 to +0.150) | 0.124 |
| t1 | XGBoost i0 | +0.143 (+0.054 to +0.234) | 0.004 | +0.066 (+0.003 to +0.132) | 0.124 |
| t1 | TabPFN i0 | +0.126 (+0.039 to +0.220) | 0.010 | +0.034 (-0.016 to +0.095) | 0.239 |
| t2 | LR i0 | +0.157 (+0.064 to +0.243) | 0.012 | +0.045 (-0.007 to +0.122) | 0.452 |
| t2 | RF i0 | +0.135 (+0.047 to +0.219) | 0.012 | +0.043 (-0.010 to +0.109) | 0.452 |
| t2 | XGBoost i1 | +0.125 (+0.027 to +0.227) | 0.012 | +0.029 (-0.033 to +0.094) | 0.709 |
| t2 | TabPFN i0 | +0.128 (+0.034 to +0.218) | 0.012 | +0.020 (-0.018 to +0.083) | 0.709 |

**NHANES:** the AUROC gain from routine laboratory data is shown on the test set for every model in t1 and t2
(+0.013 to +0.030, all Holm-adjusted p < 0.05).
**Shanghai:** an AUROC gain is not demonstrated on the test set for any model (0 of 8 comparisons
with Holm-adjusted p < 0.05). The DM AUPRC gain is shown on the full test set but is concentrated in people with
GGT > 200 U/L; not demonstrated in the remaining participants. The exclusion removes the people for whom a laboratory
feature is most informative, so it shows that the gain is concentrated in a small group, not that it is absent.

## D. Cross-dataset evaluation (post hoc)

Plan fixed and committed before training (`D_cross_dataset/d_analysis_plan.md`). Each model was fitted once on the
dev set of one dataset (shared, harmonised features; i0; 30 Optuna trials; all preprocessing and the decision rule
from the training dataset) and scored on both test sets, so internal and external results on a test set come from
the same two fits: 112 fits. Age is capped at 80 and the Shanghai implausible-value rules are applied in both
datasets (`d_fixed_rule_counts.csv`). The primary set leaves out the eight self-reported history items (f1 9 /
f2 39 features); S1 to S3 are sensitivity analyses. Waist: Shanghai "classic" waist (`waist1`); the NHANES
measurement site differs. AUPRC and Brier depend on prevalence and are compared only on the same test set.

**Primary set, AUROC (macro for t1) on each test set.** External - internal is a paired bootstrap on the same
people (1,000 resamples), Holm over the four models within test set, features, task and metric
(`d_metrics_long.csv`, `d_drop_external_minus_internal.csv`). CDRS uses its own published inputs:

| test set | task | features | model | internal (trained on test set's dataset) | external (trained on the other dataset) | external - internal (95% CI) | p_holm |
|---|---|---|---|---|---|---|---|
| Shanghai | t1 | f1 (9) | LR | 0.672 (0.641 to 0.704) | 0.661 (0.628 to 0.694) | -0.011 (-0.019 to -0.003) | 0.007 |
| Shanghai | t1 | f1 (9) | RF | 0.676 (0.648 to 0.705) | 0.639 (0.605 to 0.670) | -0.037 (-0.057 to -0.016) | 0.004 |
| Shanghai | t1 | f1 (9) | XGBoost | 0.670 (0.639 to 0.702) | 0.634 (0.601 to 0.666) | -0.035 (-0.050 to -0.020) | 0.004 |
| Shanghai | t1 | f1 (9) | TabPFN | 0.680 (0.651 to 0.712) | 0.653 (0.621 to 0.686) | -0.028 (-0.040 to -0.016) | 0.004 |
| Shanghai | t1 | f2 (39) | LR | 0.686 (0.656 to 0.718) | 0.676 (0.644 to 0.709) | -0.010 (-0.024 to +0.004) | 0.387 |
| Shanghai | t1 | f2 (39) | RF | 0.684 (0.654 to 0.717) | 0.678 (0.647 to 0.708) | -0.007 (-0.025 to +0.011) | 0.657 |
| Shanghai | t1 | f2 (39) | XGBoost | 0.682 (0.651 to 0.713) | 0.673 (0.641 to 0.703) | -0.009 (-0.026 to +0.009) | 0.657 |
| Shanghai | t1 | f2 (39) | TabPFN | 0.697 (0.669 to 0.729) | 0.674 (0.644 to 0.705) | -0.023 (-0.039 to -0.009) | 0.012 |
| Shanghai | t2 | f1 (9) | LR | 0.755 (0.699 to 0.811) | 0.725 (0.665 to 0.783) | -0.030 (-0.049 to -0.011) | 0.004 |
| Shanghai | t2 | f1 (9) | RF | 0.756 (0.700 to 0.812) | 0.656 (0.593 to 0.718) | -0.100 (-0.139 to -0.063) | 0.004 |
| Shanghai | t2 | f1 (9) | XGBoost | 0.759 (0.703 to 0.814) | 0.667 (0.606 to 0.729) | -0.092 (-0.127 to -0.060) | 0.004 |
| Shanghai | t2 | f1 (9) | TabPFN | 0.755 (0.696 to 0.811) | 0.704 (0.643 to 0.759) | -0.051 (-0.080 to -0.026) | 0.004 |
| Shanghai | t2 | f2 (39) | LR | 0.786 (0.734 to 0.836) | 0.756 (0.698 to 0.815) | -0.030 (-0.059 to -0.004) | 0.057 |
| Shanghai | t2 | f2 (39) | RF | 0.755 (0.691 to 0.817) | 0.757 (0.697 to 0.814) | +0.002 (-0.052 to +0.052) | 1.000 |
| Shanghai | t2 | f2 (39) | XGBoost | 0.766 (0.706 to 0.826) | 0.763 (0.710 to 0.818) | -0.003 (-0.042 to +0.033) | 1.000 |
| Shanghai | t2 | f2 (39) | TabPFN | 0.796 (0.746 to 0.848) | 0.738 (0.680 to 0.797) | -0.058 (-0.093 to -0.027) | 0.004 |
| Shanghai | t2 | published inputs | CDRS |  |  | AUROC 0.712 (0.652 to 0.775) |  |
| NHANES | t1 | f1 (9) | LR | 0.740 (0.724 to 0.754) | 0.726 (0.711 to 0.740) | -0.014 (-0.021 to -0.007) | 0.004 |
| NHANES | t1 | f1 (9) | RF | 0.731 (0.715 to 0.745) | 0.668 (0.652 to 0.684) | -0.063 (-0.078 to -0.047) | 0.004 |
| NHANES | t1 | f1 (9) | XGBoost | 0.735 (0.720 to 0.749) | 0.701 (0.686 to 0.716) | -0.034 (-0.045 to -0.022) | 0.004 |
| NHANES | t1 | f1 (9) | TabPFN | 0.742 (0.727 to 0.757) | 0.683 (0.668 to 0.700) | -0.059 (-0.072 to -0.045) | 0.004 |
| NHANES | t1 | f2 (39) | LR | 0.761 (0.748 to 0.775) | 0.738 (0.724 to 0.752) | -0.023 (-0.032 to -0.016) | 0.004 |
| NHANES | t1 | f2 (39) | RF | 0.758 (0.745 to 0.772) | 0.711 (0.695 to 0.726) | -0.047 (-0.058 to -0.038) | 0.004 |
| NHANES | t1 | f2 (39) | XGBoost | 0.758 (0.745 to 0.772) | 0.715 (0.699 to 0.730) | -0.044 (-0.055 to -0.033) | 0.004 |
| NHANES | t1 | f2 (39) | TabPFN | 0.769 (0.755 to 0.783) | 0.727 (0.712 to 0.742) | -0.042 (-0.052 to -0.032) | 0.004 |
| NHANES | t2 | f1 (9) | LR | 0.769 (0.743 to 0.794) | 0.755 (0.729 to 0.779) | -0.014 (-0.029 to +0.001) | 0.067 |
| NHANES | t2 | f1 (9) | RF | 0.750 (0.724 to 0.775) | 0.707 (0.678 to 0.735) | -0.042 (-0.071 to -0.014) | 0.006 |
| NHANES | t2 | f1 (9) | XGBoost | 0.765 (0.739 to 0.788) | 0.695 (0.668 to 0.723) | -0.069 (-0.097 to -0.041) | 0.004 |
| NHANES | t2 | f1 (9) | TabPFN | 0.766 (0.740 to 0.792) | 0.700 (0.672 to 0.727) | -0.067 (-0.093 to -0.039) | 0.004 |
| NHANES | t2 | f2 (39) | LR | 0.796 (0.773 to 0.820) | 0.771 (0.745 to 0.795) | -0.026 (-0.043 to -0.010) | 0.005 |
| NHANES | t2 | f2 (39) | RF | 0.782 (0.757 to 0.809) | 0.725 (0.695 to 0.754) | -0.057 (-0.084 to -0.033) | 0.004 |
| NHANES | t2 | f2 (39) | XGBoost | 0.797 (0.773 to 0.820) | 0.727 (0.698 to 0.754) | -0.071 (-0.095 to -0.046) | 0.004 |
| NHANES | t2 | f2 (39) | TabPFN | 0.801 (0.777 to 0.825) | 0.751 (0.727 to 0.777) | -0.050 (-0.071 to -0.028) | 0.004 |
| NHANES | t2 | published inputs | CDRS |  |  | AUROC 0.748 (0.720 to 0.776) |  |

**Primary f2, other metrics, t1** (same test set compared only; calibration of the raw probabilities, one vs rest):

| test set | model | trained on | DM AUPRC | Brier | macro F1 | DM cal. slope | DM cal. intercept |
|---|---|---|---|---|---|---|---|
| Shanghai | LR | Shanghai | 0.267 (0.170 to 0.377) | 0.310 (0.288 to 0.335) | 0.461 (0.422 to 0.500) | 0.900 (0.727 to 1.095) | -0.220 (-0.485 to 0.028) |
| Shanghai | LR | NHANES | 0.227 (0.144 to 0.326) | 0.329 (0.306 to 0.352) | 0.444 (0.411 to 0.477) | 0.750 (0.569 to 0.963) | -0.633 (-0.898 to -0.397) |
| Shanghai | RF | Shanghai | 0.257 (0.166 to 0.369) | 0.312 (0.290 to 0.335) | 0.452 (0.417 to 0.486) | 1.045 (0.815 to 1.328) | -0.185 (-0.439 to 0.045) |
| Shanghai | RF | NHANES | 0.140 (0.094 to 0.215) | 0.323 (0.302 to 0.345) | 0.408 (0.380 to 0.439) | 1.021 (0.760 to 1.361) | -0.440 (-0.696 to -0.216) |
| Shanghai | XGBoost | Shanghai | 0.252 (0.160 to 0.374) | 0.314 (0.291 to 0.338) | 0.451 (0.413 to 0.490) | 0.946 (0.759 to 1.161) | -0.232 (-0.494 to 0.007) |
| Shanghai | XGBoost | NHANES | 0.144 (0.098 to 0.231) | 0.332 (0.310 to 0.354) | 0.407 (0.379 to 0.439) | 0.792 (0.604 to 1.013) | -0.683 (-0.953 to -0.439) |
| Shanghai | TabPFN | Shanghai | 0.248 (0.158 to 0.362) | 0.312 (0.290 to 0.335) | 0.447 (0.410 to 0.485) | 0.818 (0.651 to 1.012) | -0.295 (-0.567 to -0.050) |
| Shanghai | TabPFN | NHANES | 0.159 (0.106 to 0.253) | 0.343 (0.322 to 0.363) | 0.402 (0.374 to 0.430) | 0.813 (0.624 to 1.058) | -0.866 (-1.129 to -0.629) |
| NHANES | LR | NHANES | 0.227 (0.192 to 0.276) | 0.394 (0.379 to 0.409) | 0.480 (0.459 to 0.500) | 0.827 (0.726 to 0.940) | -0.021 (-0.147 to 0.102) |
| NHANES | LR | Shanghai | 0.193 (0.162 to 0.234) | 0.407 (0.393 to 0.422) | 0.455 (0.434 to 0.476) | 0.820 (0.714 to 0.926) | 0.388 (0.263 to 0.509) |
| NHANES | RF | NHANES | 0.232 (0.195 to 0.279) | 0.394 (0.380 to 0.408) | 0.479 (0.459 to 0.498) | 1.089 (0.931 to 1.257) | -0.069 (-0.191 to 0.044) |
| NHANES | RF | Shanghai | 0.165 (0.140 to 0.199) | 0.421 (0.407 to 0.435) | 0.424 (0.405 to 0.440) | 1.213 (1.018 to 1.409) | 0.144 (0.023 to 0.257) |
| NHANES | XGBoost | NHANES | 0.234 (0.197 to 0.283) | 0.394 (0.379 to 0.409) | 0.484 (0.464 to 0.504) | 0.902 (0.795 to 1.026) | -0.028 (-0.153 to 0.095) |
| NHANES | XGBoost | Shanghai | 0.166 (0.141 to 0.203) | 0.419 (0.403 to 0.435) | 0.427 (0.406 to 0.446) | 0.989 (0.854 to 1.149) | 0.166 (0.045 to 0.285) |
| NHANES | TabPFN | NHANES | 0.253 (0.213 to 0.304) | 0.389 (0.374 to 0.404) | 0.497 (0.477 to 0.518) | 0.789 (0.696 to 0.899) | -0.004 (-0.130 to 0.122) |
| NHANES | TabPFN | Shanghai | 0.191 (0.162 to 0.235) | 0.413 (0.400 to 0.427) | 0.455 (0.438 to 0.473) | 0.917 (0.794 to 1.056) | -0.413 (-0.534 to -0.298) |

**Primary f2, other metrics, t2:**

| test set | model | trained on | AUPRC | Brier | macro F1 | cal. slope | cal. intercept |
|---|---|---|---|---|---|---|---|
| Shanghai | LR | Shanghai | 0.265 (0.167 to 0.379) | 0.034 (0.027 to 0.041) | 0.642 (0.592 to 0.689) | 0.870 (0.710 to 1.050) | -0.230 (-0.502 to 0.023) |
| Shanghai | LR | NHANES | 0.219 (0.138 to 0.319) | 0.037 (0.030 to 0.044) | 0.611 (0.565 to 0.655) | 0.771 (0.601 to 0.964) | -0.567 (-0.835 to -0.327) |
| Shanghai | RF | Shanghai | 0.257 (0.168 to 0.371) | 0.034 (0.027 to 0.041) | 0.611 (0.570 to 0.655) | 1.106 (0.861 to 1.373) | -0.313 (-0.564 to -0.083) |
| Shanghai | RF | NHANES | 0.182 (0.113 to 0.282) | 0.040 (0.034 to 0.046) | 0.587 (0.553 to 0.624) | 0.977 (0.717 to 1.302) | -0.922 (-1.178 to -0.702) |
| Shanghai | XGBoost | Shanghai | 0.261 (0.170 to 0.379) | 0.035 (0.028 to 0.042) | 0.612 (0.569 to 0.652) | 0.740 (0.591 to 0.915) | -0.373 (-0.662 to -0.112) |
| Shanghai | XGBoost | NHANES | 0.123 (0.084 to 0.192) | 0.040 (0.033 to 0.047) | 0.574 (0.536 to 0.613) | 0.774 (0.598 to 0.978) | -0.735 (-1.006 to -0.487) |
| Shanghai | TabPFN | Shanghai | 0.253 (0.161 to 0.364) | 0.035 (0.028 to 0.042) | 0.619 (0.571 to 0.667) | 0.795 (0.630 to 0.983) | -0.344 (-0.610 to -0.090) |
| Shanghai | TabPFN | NHANES | 0.143 (0.094 to 0.232) | 0.041 (0.034 to 0.048) | 0.591 (0.550 to 0.634) | 0.693 (0.504 to 0.919) | -0.814 (-1.078 to -0.569) |
| NHANES | LR | NHANES | 0.228 (0.193 to 0.277) | 0.063 (0.058 to 0.069) | 0.605 (0.582 to 0.630) | 0.842 (0.747 to 0.951) | -0.034 (-0.160 to 0.092) |
| NHANES | LR | Shanghai | 0.193 (0.162 to 0.234) | 0.065 (0.059 to 0.072) | 0.584 (0.558 to 0.611) | 0.770 (0.672 to 0.868) | 0.369 (0.242 to 0.492) |
| NHANES | RF | NHANES | 0.217 (0.184 to 0.260) | 0.063 (0.058 to 0.069) | 0.615 (0.591 to 0.639) | 0.830 (0.709 to 0.977) | -0.109 (-0.237 to 0.011) |
| NHANES | RF | Shanghai | 0.163 (0.137 to 0.198) | 0.068 (0.062 to 0.073) | 0.469 (0.454 to 0.483) | 1.378 (1.132 to 1.662) | -0.527 (-0.647 to -0.416) |
| NHANES | XGBoost | NHANES | 0.251 (0.208 to 0.303) | 0.062 (0.056 to 0.068) | 0.606 (0.580 to 0.633) | 0.848 (0.756 to 0.952) | 0.028 (-0.101 to 0.153) |
| NHANES | XGBoost | Shanghai | 0.166 (0.140 to 0.203) | 0.070 (0.064 to 0.076) | 0.565 (0.547 to 0.586) | 0.595 (0.506 to 0.694) | -0.364 (-0.500 to -0.237) |
| NHANES | TabPFN | NHANES | 0.245 (0.205 to 0.295) | 0.062 (0.057 to 0.068) | 0.600 (0.574 to 0.627) | 0.779 (0.690 to 0.882) | 0.011 (-0.115 to 0.137) |
| NHANES | TabPFN | Shanghai | 0.184 (0.156 to 0.227) | 0.066 (0.061 to 0.072) | 0.577 (0.556 to 0.599) | 0.874 (0.757 to 1.012) | -0.361 (-0.484 to -0.243) |

**AUROC drop (external - internal) in every analysis set** (* Holm-adjusted p < 0.05; full CIs in
`d_drop_external_minus_internal.csv`, `d_drop_auroc_table.csv`):

| test set | task | analysis set | features | LR | RF | XGBoost | TabPFN |
|---|---|---|---|---|---|---|---|
| Shanghai | t1 | primary | f1 (9) | -0.011* | -0.037* | -0.035* | -0.028* |
| Shanghai | t1 | primary | f2 (39) | -0.010 | -0.007 | -0.009 | -0.023* |
| Shanghai | t1 | S1 no drift labs | f2_nodrift (35) | -0.013 | -0.012 | -0.009 | -0.028* |
| Shanghai | t1 | S2 all 17 | f1_all17 (17) | -0.008 | -0.034* | -0.031* | -0.032* |
| Shanghai | t1 | S2 all 17 | f2_all17 (47) | -0.014 | -0.011 | -0.016 | -0.027* |
| Shanghai | t1 | S3 no waist | f1_nowaist (8) | -0.009* | -0.048* | -0.029* | -0.024* |
| Shanghai | t1 | S3 no waist | f2_nowaist (38) | -0.011 | -0.019 | -0.020 | -0.024* |
| Shanghai | t2 | primary | f1 (9) | -0.030* | -0.100* | -0.092* | -0.051* |
| Shanghai | t2 | primary | f2 (39) | -0.030 | +0.002 | -0.003 | -0.058* |
| Shanghai | t2 | S1 no drift labs | f2_nodrift (35) | -0.030 | +0.011 | -0.022 | -0.064* |
| Shanghai | t2 | S2 all 17 | f1_all17 (17) | -0.022* | -0.122* | -0.075* | -0.064* |
| Shanghai | t2 | S2 all 17 | f2_all17 (47) | -0.032 | +0.009 | -0.036 | -0.072* |
| Shanghai | t2 | S3 no waist | f1_nowaist (8) | -0.029* | -0.104* | -0.096* | -0.042* |
| Shanghai | t2 | S3 no waist | f2_nowaist (38) | -0.034* | +0.023 | -0.010 | -0.062* |
| NHANES | t1 | primary | f1 (9) | -0.014* | -0.063* | -0.034* | -0.059* |
| NHANES | t1 | primary | f2 (39) | -0.023* | -0.047* | -0.044* | -0.042* |
| NHANES | t1 | S1 no drift labs | f2_nodrift (35) | -0.024* | -0.042* | -0.040* | -0.039* |
| NHANES | t1 | S2 all 17 | f1_all17 (17) | -0.024* | -0.072* | -0.036* | -0.064* |
| NHANES | t1 | S2 all 17 | f2_all17 (47) | -0.021* | -0.040* | -0.044* | -0.042* |
| NHANES | t1 | S3 no waist | f1_nowaist (8) | -0.010* | -0.038* | -0.026* | -0.049* |
| NHANES | t1 | S3 no waist | f2_nowaist (38) | -0.022* | -0.034* | -0.037* | -0.038* |
| NHANES | t2 | primary | f1 (9) | -0.014 | -0.042* | -0.069* | -0.067* |
| NHANES | t2 | primary | f2 (39) | -0.026* | -0.057* | -0.071* | -0.050* |
| NHANES | t2 | S1 no drift labs | f2_nodrift (35) | -0.022* | -0.065* | -0.051* | -0.043* |
| NHANES | t2 | S2 all 17 | f1_all17 (17) | -0.020* | -0.057* | -0.049* | -0.064* |
| NHANES | t2 | S2 all 17 | f2_all17 (47) | -0.026* | -0.065* | -0.066* | -0.048* |
| NHANES | t2 | S3 no waist | f1_nowaist (8) | -0.014 | -0.037* | -0.049* | -0.059* |
| NHANES | t2 | S3 no waist | f2_nowaist (38) | -0.025* | -0.071* | -0.071* | -0.048* |

In the primary set, 25 of 32 AUROC differences between the externally and the internally trained model
have a Holm-adjusted p < 0.05 (25 lower, 0 higher for the external model). The differences range
from -0.071 to -0.014 on the NHANES test set and from
-0.100 to +0.002 on the Shanghai test set. In S1 to S3,
61 of 80 AUROC differences have a Holm-adjusted p < 0.05. A drop without a significant difference
is not evidence of equivalence: the Shanghai test set has 69 DM cases (of
1,762), so its CIs are wide, and the training sets differ in size (Shanghai dev
4,111 people with 239 DM, NHANES dev
7,714 with 632 DM; `d2_sample_sizes.csv`).

**Ranking of the external models** (point estimates, not a test): across the 8 primary test set / feature
set / task cells, the highest external AUROC belongs to: LR 6, RF 1, XGBoost 1, TabPFN 0; the smallest drop to: LR 6, RF 2, XGBoost 0, TabPFN 0.

**LR - TabPFN, external models, primary set** (paired bootstrap of AUROC on the same people, 1,000 resamples, Holm
over the 8 cells; `d2_lr_minus_tabpfn_external.csv`):

| test set | trained on | features | task | LR - TabPFN AUROC (95% CI) | p | p_holm |
|---|---|---|---|---|---|---|
| Shanghai | NHANES | f1 (9) | t1 | +0.008 (+0.000 to +0.016) | 0.051 | 0.153 |
| Shanghai | NHANES | f1 (9) | t2 | +0.021 (+0.003 to +0.039) | 0.029 | 0.135 |
| Shanghai | NHANES | f2 (39) | t1 | +0.002 (-0.008 to +0.013) | 0.700 | 0.700 |
| Shanghai | NHANES | f2 (39) | t2 | +0.018 (-0.000 to +0.039) | 0.057 | 0.153 |
| NHANES | Shanghai | f1 (9) | t1 | +0.042 (+0.032 to +0.052) | < 0.001 | 0.008 |
| NHANES | Shanghai | f1 (9) | t2 | +0.055 (+0.039 to +0.070) | < 0.001 | 0.008 |
| NHANES | Shanghai | f2 (39) | t1 | +0.011 (+0.002 to +0.020) | 0.027 | 0.135 |
| NHANES | Shanghai | f2 (39) | t2 | +0.020 (+0.004 to +0.035) | 0.021 | 0.126 |

LR transfers better than TabPFN in 2 of 8 cells (NHANES test set, f1 t1; NHANES test set, f1 t2). In the other cells the difference is
not shown after Holm adjustment, so LR ranks above TabPFN on the point estimate only.

**Model - CDRS on the same test set, t2** (DeLong test of AUROC on the same people, primary; paired bootstrap with
20,000 resamples as a check; Holm over all 32 comparisons for each;
`d2_minus_cdrs.csv`). The earlier version used a 1,000-resample bootstrap, whose smallest p (1/1001) is too coarse for
Holm over 32 tests:

| test set | trained on | direction | features | model | model - CDRS AUROC, DeLong (95% CI) | p_holm, DeLong | bootstrap 95% CI | p_holm, bootstrap |
|---|---|---|---|---|---|---|---|---|
| Shanghai | Shanghai | internal | f1 (9) | LR | +0.043 (+0.011 to +0.075) | 0.151 | +0.011 to +0.074 | 0.173 |
| Shanghai | Shanghai | internal | f1 (9) | RF | +0.044 (+0.014 to +0.074) | 0.093 | +0.014 to +0.075 | 0.089 |
| Shanghai | Shanghai | internal | f1 (9) | XGBoost | +0.047 (+0.012 to +0.082) | 0.163 | +0.011 to +0.082 | 0.183 |
| Shanghai | Shanghai | internal | f1 (9) | TabPFN | +0.043 (+0.013 to +0.072) | 0.095 | +0.013 to +0.072 | 0.107 |
| Shanghai | Shanghai | internal | f2 (39) | LR | +0.074 (+0.034 to +0.114) | 0.008 | +0.034 to +0.115 | 0.012 |
| Shanghai | Shanghai | internal | f2 (39) | RF | +0.043 (-0.006 to +0.092) | 0.931 | -0.005 to +0.093 | 0.909 |
| Shanghai | Shanghai | internal | f2 (39) | XGBoost | +0.054 (+0.010 to +0.098) | 0.228 | +0.009 to +0.098 | 0.250 |
| Shanghai | Shanghai | internal | f2 (39) | TabPFN | +0.084 (+0.047 to +0.121) | < 0.001 | +0.048 to +0.122 | 0.002 |
| Shanghai | NHANES | external | f1 (9) | LR | +0.013 (-0.014 to +0.040) | 1.000 | -0.015 to +0.040 | 1.000 |
| Shanghai | NHANES | external | f1 (9) | RF | -0.056 (-0.094 to -0.018) | 0.087 | -0.094 to -0.018 | 0.073 |
| Shanghai | NHANES | external | f1 (9) | XGBoost | -0.045 (-0.079 to -0.011) | 0.177 | -0.080 to -0.010 | 0.212 |
| Shanghai | NHANES | external | f1 (9) | TabPFN | -0.008 (-0.043 to +0.026) | 1.000 | -0.044 to +0.026 | 1.000 |
| Shanghai | NHANES | external | f2 (39) | LR | +0.044 (+0.011 to +0.077) | 0.169 | +0.010 to +0.078 | 0.174 |
| Shanghai | NHANES | external | f2 (39) | RF | +0.045 (-0.009 to +0.098) | 0.931 | -0.010 to +0.098 | 0.909 |
| Shanghai | NHANES | external | f2 (39) | XGBoost | +0.051 (+0.011 to +0.091) | 0.206 | +0.010 to +0.091 | 0.226 |
| Shanghai | NHANES | external | f2 (39) | TabPFN | +0.026 (-0.013 to +0.065) | 1.000 | -0.014 to +0.065 | 1.000 |
| NHANES | NHANES | internal | f1 (9) | LR | +0.021 (+0.004 to +0.037) | 0.228 | +0.004 to +0.037 | 0.226 |
| NHANES | NHANES | internal | f1 (9) | RF | +0.002 (-0.017 to +0.020) | 1.000 | -0.017 to +0.020 | 1.000 |
| NHANES | NHANES | internal | f1 (9) | XGBoost | +0.016 (-0.001 to +0.034) | 0.776 | -0.001 to +0.034 | 0.725 |
| NHANES | NHANES | internal | f1 (9) | TabPFN | +0.018 (+0.001 to +0.035) | 0.490 | +0.001 to +0.035 | 0.471 |
| NHANES | NHANES | internal | f2 (39) | LR | +0.048 (+0.027 to +0.069) | < 0.001 | +0.028 to +0.069 | 0.002 |
| NHANES | NHANES | internal | f2 (39) | RF | +0.034 (+0.010 to +0.058) | 0.112 | +0.010 to +0.058 | 0.112 |
| NHANES | NHANES | internal | f2 (39) | XGBoost | +0.049 (+0.027 to +0.071) | < 0.001 | +0.027 to +0.071 | 0.002 |
| NHANES | NHANES | internal | f2 (39) | TabPFN | +0.053 (+0.031 to +0.074) | < 0.001 | +0.031 to +0.075 | 0.002 |
| NHANES | Shanghai | external | f1 (9) | LR | +0.006 (-0.013 to +0.026) | 1.000 | -0.013 to +0.026 | 1.000 |
| NHANES | Shanghai | external | f1 (9) | RF | -0.041 (-0.065 to -0.017) | 0.022 | -0.065 to -0.017 | 0.019 |
| NHANES | Shanghai | external | f1 (9) | XGBoost | -0.053 (-0.077 to -0.028) | < 0.001 | -0.078 to -0.028 | 0.002 |
| NHANES | Shanghai | external | f1 (9) | TabPFN | -0.049 (-0.073 to -0.024) | 0.003 | -0.073 to -0.024 | 0.004 |
| NHANES | Shanghai | external | f2 (39) | LR | +0.022 (-0.004 to +0.048) | 0.931 | -0.004 to +0.048 | 0.909 |
| NHANES | Shanghai | external | f2 (39) | RF | -0.023 (-0.051 to +0.005) | 0.931 | -0.051 to +0.005 | 0.909 |
| NHANES | Shanghai | external | f2 (39) | XGBoost | -0.022 (-0.048 to +0.004) | 0.931 | -0.048 to +0.004 | 0.909 |
| NHANES | Shanghai | external | f2 (39) | TabPFN | +0.003 (-0.022 to +0.028) | 1.000 | -0.022 to +0.028 | 1.000 |

Internally trained models have a higher AUROC than CDRS (DeLong, Holm-adjusted p < 0.05) in 5 of 16
comparisons (all f2). Externally trained models: higher in 0 and lower in 3 of 16
comparisons (lower: RF, XGBoost, TabPFN (f1, trained on Shanghai, tested on NHANES)); for the rest no difference from CDRS is shown after Holm adjustment, which does not show
equivalence. The bootstrap check gives the same counts.

**Independent check** (recomputed with scikit-learn directly from the saved probabilities, without
`src/evaluation.py`; `d2_independent_check.csv`): the largest absolute difference from the reported value is
0.0e+00.

| quantity | recomputed (sklearn) | reported | reported in |
|---|---|---|---|
| NHANES test, f2 t1 TabPFN internal: AUROC | 0.769459 | 0.769459 | d_metrics_long.csv |
| NHANES test, f2 t1 TabPFN external: AUROC | 0.727322 | 0.727322 | d_metrics_long.csv |
| NHANES test, f2 t1 LR external: AUROC | 0.738066 | 0.738066 | d_metrics_long.csv |
| Shanghai test, f2 t2 RF external: AUROC | 0.757013 | 0.757013 | d_metrics_long.csv |
| Shanghai test, f2 t2 TabPFN internal: AUROC | 0.796481 | 0.796481 | d_metrics_long.csv |
| Shanghai test: CDRS AUROC | 0.712276 | 0.712276 | d_metrics_long.csv |
| NHANES test: CDRS AUROC | 0.748168 | 0.748168 | d_metrics_long.csv |
| NHANES test, f2 t1 TabPFN internal: DM AUPRC | 0.253238 | 0.253238 | d_metrics_long.csv |
| Shanghai test, f2 t2 LR internal: Brier | 0.033602 | 0.033602 | d_metrics_long.csv |
| NHANES test, f1 t1 RF: external - internal AUROC | -0.063159 | -0.063159 | d_drop_external_minus_internal.csv |

## Paper claims that must change

1. **"Routine laboratory data improve performance in both main datasets."** Change. Shown for NHANES (AUROC, both
   tasks, all models). For Shanghai an AUROC gain is not demonstrated on the test set; the DM AUPRC gain is
   concentrated in people with GGT > 200 U/L and not demonstrated in the remaining participants. DM-vs-rest AUROC in
   Shanghai t1 rose for LR only (+0.041, 95% CI +0.010 to +0.073, Holm p =
   0.044; 3 other models not shown) (C).
2. **"TabPFN is ahead at every training size, with the largest lead on small samples."** Change. Against tuned
   baselines TabPFN's mean is still higher at every size on the development set, but the lead over tuned LR is not
   largest at small sizes, and at n = 100 in Shanghai t1 TabPFN wins only 8 of 15 pairs. TabPFN was run with
   default settings and the curves are development-set results (B).
3. **"TabPFN trained on 500 people matches LR trained on 2,000."** Not supported against tuned LR (it holds only
   against default LR) (B).
4. **The 0.007 difference between TabPFN and LR without class weights in NHANES.** Keep the number, but describe it as
   statistically significant but small and post hoc, and report it next to the planned comparison (A1).
5. **NHANES test TabPFN - LR = 0.029.** The unrounded difference is 0.028; differences must be computed from
   unrounded values (A5).
6. **"Class weights lowered LR AUROC by 0.017 in NHANES."** The development-set difference is 0.020 (A5).
7. **"Removing class weights changed RF and XGBoost by less than 0.010."** True for the macro AUROC point estimates
   only; the gains are significant, their CIs pass 0.010 and the prediabetes AUROC gains exceed 0.010 (A5).
8. **Daily laboratory correction (Shanghai).** Report +0.011 (0.001 to 0.020), not 0.010 (0.001 to 0.019) (A4).
9. **Calibration and Brier score.** The planned NHANES t1 LR with class weights has a Brier score worse than the
   constant prevalence predictor (0.504 vs 0.458); any statement that all models
   are well calibrated must change (A2, A3).
10. **Population description.** Describe the Shanghai data as a "dataset released by a Shanghai hospital, recruitment
    site to be confirmed", not as Shanghai patients (the data dictionary mentions the Jinuo ethnic group).
11. **Generalisation across datasets (new, D).** Any statement that the models transfer between the two datasets
    must cite the primary cross-dataset result: 25 of 32 external models have a significantly lower AUROC
    than the internal model on the same test set (Holm-adjusted p < 0.05), with the shared, harmonised features only.
    The analysis is post hoc, uses fewer features than the main models, and the waist measurement site differs.
    Any statement that TabPFN is the best model should be limited to internal evaluation. Trained on the other
    dataset, TabPFN has the highest point AUROC in 0 of 8 primary cells and LR in 6; "LR transfers
    better than TabPFN" is supported by the paired test only in 2 of 8 cells (NHANES test set, f1 t1; NHANES test set, f1 t2), and is a
    ranking elsewhere. Non-significant drops must not be described as equivalent performance.
