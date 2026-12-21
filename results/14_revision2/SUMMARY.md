# Revision 2 (post hoc): leakage on the test set, transfer with equal training size, practical value

Every analysis here is **post hoc**: both test sets had been used before. Every table carries `analysis = "post hoc"`.
The plan (`analysis_plan.md`) was committed (0080185) before any model of this part was trained; it has one dated
note, added before that commit. Nothing in the plan was changed after results were seen.

## Setup

- Scripts: `notebooks/14_revision2_1_leakage_test.py` (`check`, `fit-cpu`, `fit-tabpfn`, `kept`, `analyze`),
  `notebooks/14_revision2_2_size_matched.py` (`fit-cpu`, `fit-tabpfn`, `analyze`),
  `notebooks/14_revision2_3_utility.py` (`analyze`, `independent-check`); bootstrap helpers in `src/revision2.py`
  (they call `E.ranking_metrics` and `R.bootstrap_p`; resamples are drawn as in `R.paired_bootstrap`).
- Tuning: Optuna TPE, 30 trials (TabPFN too), inner 3-fold, log loss, seed 42, through `R.fit_final` /
  `M.train_predict`. The per-fold `Cleaner`, all learned preprocessing and the decision rule come from training data
  only. No test set was used for tuning, feature selection, thresholds or recalibration.
- Inference: paired bootstrap on the same test people, 10,000 resamples, seed 0, 95% percentile CI,
  p = (count + 1) / (B + 1), so the smallest possible p is about 0.0001 (shown as < 0.001). All prediction vectors
  on one test set share the same resample indices, so differences, means over models or seeds and the clean-model
  spread are computed per resample. Holm within the families in the plan. Differences from unrounded values.
- Fits: Experiment 1, 32 (8 TabPFN); Experiment 2, 80 (20 TabPFN). Checkpoints in
  `results/checkpoints/revision2/`; nothing existing was overwritten. Test predictions, final parameters and kept
  features are saved (`e1_test_predictions.csv.gz`, `e1_fits.csv`, `e1_features_kept_check.csv`,
  `e2_test_predictions.csv.gz`, `e2_fits.csv`).
- Hardware: RTX 3060 12 GB (TabPFN), CPU fits with 4 workers. Run logs in `logs/`.

## Experiment 1. Leaked columns on the held-out Shanghai test set

f2 plus `ThalussemiaAND`, `VAR00001`, both, or `FPG` + `PG2h` (upper reference), coded as in the development
leakage ablation; each final model (same task, model and imbalance strategy) re-tuned and refitted on the whole dev
set (4,111) and scored once on the test set (1,762). The `Cleaner` kept every added column in all 32 fits
(`e1_features_kept_check.csv`).

**Direct test of the main claim** (t1 macro AUROC, `e1_main_claim.csv`). a = mean over the four models of
[leaked - clean]; b = max - min of the four clean models; both per resample. Holm over the two primary columns.

| column set | statistic | estimate (95% CI) | p | p_holm |
|---|---|---|---|---|
| clean models | b: spread (max - min) | +0.006 (+0.004 to +0.023) |  |  |
| f2 + ThalussemiaAND (primary) | a: mean leakage gain | +0.088 (+0.072 to +0.104) | < 0.001 |  |
| f2 + ThalussemiaAND (primary) | a - b | +0.081 (+0.056 to +0.095) | < 0.001 | < 0.001 |
| f2 + VAR00001 (primary) | a: mean leakage gain | +0.154 (+0.129 to +0.180) | < 0.001 |  |
| f2 + VAR00001 (primary) | a - b | +0.147 (+0.115 to +0.170) | < 0.001 | < 0.001 |
| f2 + both (secondary) | a: mean leakage gain | +0.192 (+0.167 to +0.219) | < 0.001 |  |
| f2 + both (secondary) | a - b | +0.186 (+0.153 to +0.209) | < 0.001 |  |

The max - min of four noisy AUROCs is biased upwards under resampling, so b overstates the true model spread and
this test is conservative. **On the test set, each leaked column changes t1 macro AUROC by more than the spread between
the four clean models.**

**Leaked - clean per model** (`e1_leaked_minus_clean.csv`; Holm over the four models within task, set and metric):

| task, metric | set | LR | RF | XGBoost | TabPFN |
|---|---|---|---|---|---|
| t1 macro AUROC | + ThalussemiaAND | +0.080 (+0.061 to +0.100) | +0.082 (+0.065 to +0.100) | +0.095 (+0.079 to +0.113) | +0.092 (+0.075 to +0.110) |
| t1 macro AUROC | + VAR00001 | +0.159 (+0.133 to +0.187) | +0.143 (+0.117 to +0.170) | +0.155 (+0.130 to +0.182) | +0.157 (+0.131 to +0.185) |
| t1 macro AUROC | + both | +0.192 (+0.165 to +0.220) | +0.184 (+0.157 to +0.211) | +0.201 (+0.174 to +0.229) | +0.193 (+0.167 to +0.221) |
| t2 AUROC | + ThalussemiaAND | +0.027 (+0.012 to +0.046) | +0.023 (-0.004 to +0.055), p_holm 0.11 | +0.042 (+0.018 to +0.068) | +0.023 (+0.008 to +0.042) |
| t2 AUROC | + VAR00001 | +0.054 (+0.027 to +0.084) | +0.076 (+0.028 to +0.129) | +0.112 (+0.073 to +0.154) | +0.071 (+0.034 to +0.112) |
| t2 AUROC | + both | +0.071 (+0.043 to +0.103) | +0.092 (+0.039 to +0.149) | +0.131 (+0.087 to +0.178) | +0.088 (+0.050 to +0.131) |

All cells have p_holm < 0.01 except the one marked. Further results in the CSV:

- The gain is concentrated in **prediabetes vs rest** (t1: +0.11 to +0.13 with `ThalussemiaAND`, +0.20 to +0.22 with
  `VAR00001`), as expected: `VAR00001` = 9 only occurs with abnormal glucose.
- **DM AUPRC rises much less.** t1 DM AUPRC: no model with `ThalussemiaAND` (p_holm 1.0 for all four); with
  `VAR00001` only TabPFN (+0.052, +0.015 to +0.092, p_holm 0.033). t2 AUPRC: with `ThalussemiaAND` only TabPFN; with
  `VAR00001` RF, XGBoost and TabPFN, not LR (p_holm 0.16). Not significant is not the same as no change.
- Upper reference (`FPG` + `PG2h`, which define the label): t1 macro AUROC 0.965 (LR) to 1.000 (trees, TabPFN).

**Ranking** (`e1_ranking.csv`, point estimates; descriptive). t1 macro AUROC, clean: TabPFN 0.693, LR 0.690, RF
0.688, XGBoost 0.686 (TabPFN first in 51% of resamples). With both columns XGBoost moves from last to first (0.887);
with `ThalussemiaAND` LR moves from second to last. t2 clean: TabPFN, LR, RF, XGBoost; with `ThalussemiaAND`, LR is
first.

**Single-feature audit of the leaked columns on the dev set** (`e1_single_feature_auroc.csv`, audit rule of
`01_eda` cell 16, no test data):

| column | AUROC t2 (DM vs rest) | AUROC t3 (abnormal vs NGR) | flagged by the 0.75 rule |
|---|---|---|---|
| VAR00001 | 0.632 | 0.701 | no |
| ThalussemiaAND | 0.613 | 0.644 | no |
| FPG (reference) | 0.865 | 0.827 | yes |
| PG2h (reference) | 0.905 | 0.880 | yes |

**Neither label-derived column would be flagged by the 0.75 single-feature rule**, although each raises test macro
AUROC by 0.08 to 0.16.

**Period difference of `ThalussemiaAND`** (pre-training check, `e1_leak_check.csv`): it flags 28.8% of people with
abnormal glucose in dev and 15.7% in test (MCV < 80 fL: 26.0% vs 18.9% of all people). Whether this is laboratory
drift or a change in the people examined is not established. Its smaller test gain is a property of the column, not
evidence that it is harmless.

## Experiment 2. Transfer with equal training size and case numbers

Five NHANES dev subsamples (seeds 0 to 4) with exactly the Shanghai dev class counts (3,020 NGR / 852 prediabetes /
239 DM; checked per seed, `e2_training_sets.csv`), harmonised features, i0, Part D code. The Shanghai-trained models
are the saved Part D fits. The training prevalence of the NHANES models therefore changes (DM 5.8% instead of 8.2%),
which mainly affects thresholds and calibration, not AUROC. AUROC (macro for t1) is the only metric.

Difference = external - internal AUROC on the same test set; for the NHANES-trained side it is the mean over the five
seeds, per resample. Holm over the four models within test set, task and feature set (`e2_vs_part_d.csv`).

| test set | task | features | model | external | internal | ext - int, size matched (95% CI) | SD over seeds | p_holm | Part D (7,714), 10k: ext - int | p_holm | Part D published p_holm (1k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shanghai | t1 | f1 | LR | 0.660 | 0.672 | -0.012 (-0.020 to -0.004) | 0.004 | 0.005 | -0.011 | 0.010 | 0.007 |
| Shanghai | t1 | f1 | RF | 0.637 | 0.676 | -0.039 (-0.058 to -0.020) | 0.007 | < 0.001 | -0.037 | 0.003 | 0.004 |
| Shanghai | t1 | f1 | XGBoost | 0.635 | 0.670 | -0.034 (-0.048 to -0.020) | 0.015 | < 0.001 | -0.035 | < 0.001 | 0.004 |
| Shanghai | t1 | f1 | TabPFN | 0.655 | 0.680 | -0.025 (-0.036 to -0.015) | 0.005 | < 0.001 | -0.028 | < 0.001 | 0.004 |
| Shanghai | t1 | f2 | LR | 0.677 | 0.686 | -0.009 (-0.023 to +0.005) | 0.006 | 0.369 | -0.010 | 0.409 | 0.387 |
| Shanghai | t1 | f2 | RF | 0.671 | 0.684 | -0.013 (-0.033 to +0.007) | 0.009 | 0.369 | -0.007 | 0.636 | 0.657 |
| Shanghai | t1 | f2 | XGBoost | 0.665 | 0.682 | -0.017 (-0.035 to +0.001) | 0.015 | 0.183 | -0.009 | 0.636 | 0.657 |
| Shanghai | t1 | f2 | TabPFN | 0.670 | 0.697 | -0.027 (-0.042 to -0.012) | 0.008 | 0.003 | -0.023 | 0.012 | 0.012 |
| Shanghai | t2 | f1 | LR | 0.728 | 0.755 | -0.028 (-0.046 to -0.009) | 0.012 | 0.004 | -0.030 | 0.004 | 0.004 |
| Shanghai | t2 | f1 | RF | 0.636 | 0.756 | -0.120 (-0.155 to -0.085) | 0.060 | < 0.001 | -0.100 | < 0.001 | 0.004 |
| Shanghai | t2 | f1 | XGBoost | 0.672 | 0.759 | -0.087 (-0.118 to -0.055) | 0.034 | < 0.001 | -0.092 | < 0.001 | 0.004 |
| Shanghai | t2 | f1 | TabPFN | 0.709 | 0.755 | -0.046 (-0.072 to -0.022) | 0.012 | < 0.001 | -0.051 | < 0.001 | 0.004 |
| Shanghai | t2 | f2 | LR | 0.757 | 0.786 | -0.030 (-0.056 to -0.004) | 0.007 | 0.082 | -0.030 | 0.093 | 0.057 |
| Shanghai | t2 | f2 | RF | 0.733 | 0.755 | -0.022 (-0.071 to +0.027) | 0.011 | 0.739 | +0.002 | 1.000 | 1.000 |
| Shanghai | t2 | f2 | XGBoost | 0.751 | 0.766 | -0.015 (-0.055 to +0.023) | 0.013 | 0.739 | -0.003 | 1.000 | 1.000 |
| Shanghai | t2 | f2 | TabPFN | 0.736 | 0.796 | -0.060 (-0.095 to -0.027) | 0.013 | 0.004 | -0.058 | 0.003 | 0.004 |
| NHANES | t1 | f1 | LR | 0.726 | 0.739 | -0.013 (-0.020 to -0.007) | 0.001 | < 0.001 | -0.014 | < 0.001 | 0.004 |
| NHANES | t1 | f1 | RF | 0.668 | 0.728 | -0.061 (-0.075 to -0.047) | 0.002 | < 0.001 | -0.063 | < 0.001 | 0.004 |
| NHANES | t1 | f1 | XGBoost | 0.701 | 0.732 | -0.031 (-0.042 to -0.020) | 0.001 | < 0.001 | -0.034 | < 0.001 | 0.004 |
| NHANES | t1 | f1 | TabPFN | 0.683 | 0.742 | -0.058 (-0.071 to -0.046) | 0.001 | < 0.001 | -0.059 | < 0.001 | 0.004 |
| NHANES | t1 | f2 | LR | 0.738 | 0.759 | -0.021 (-0.029 to -0.013) | 0.001 | < 0.001 | -0.023 | < 0.001 | 0.004 |
| NHANES | t1 | f2 | RF | 0.711 | 0.754 | -0.043 (-0.053 to -0.032) | 0.002 | < 0.001 | -0.047 | < 0.001 | 0.004 |
| NHANES | t1 | f2 | XGBoost | 0.715 | 0.754 | -0.040 (-0.050 to -0.029) | 0.003 | < 0.001 | -0.044 | < 0.001 | 0.004 |
| NHANES | t1 | f2 | TabPFN | 0.727 | 0.767 | -0.039 (-0.049 to -0.029) | 0.002 | < 0.001 | -0.042 | < 0.001 | 0.004 |
| NHANES | t2 | f1 | LR | 0.755 | 0.768 | -0.014 (-0.028 to -0.000) | 0.002 | 0.047 | -0.014 | 0.057 | 0.067 |
| NHANES | t2 | f1 | RF | 0.707 | 0.745 | -0.037 (-0.065 to -0.010) | 0.008 | 0.016 | -0.042 | 0.012 | 0.006 |
| NHANES | t2 | f1 | XGBoost | 0.695 | 0.758 | -0.062 (-0.090 to -0.035) | 0.005 | < 0.001 | -0.069 | < 0.001 | 0.004 |
| NHANES | t2 | f1 | TabPFN | 0.700 | 0.764 | -0.065 (-0.090 to -0.039) | 0.005 | < 0.001 | -0.067 | < 0.001 | 0.004 |
| NHANES | t2 | f2 | LR | 0.771 | 0.793 | -0.022 (-0.039 to -0.006) | 0.002 | 0.008 | -0.026 | 0.002 | 0.005 |
| NHANES | t2 | f2 | RF | 0.725 | 0.771 | -0.046 (-0.071 to -0.021) | 0.004 | < 0.001 | -0.057 | < 0.001 | 0.004 |
| NHANES | t2 | f2 | XGBoost | 0.727 | 0.785 | -0.058 (-0.081 to -0.035) | 0.005 | < 0.001 | -0.071 | < 0.001 | 0.004 |
| NHANES | t2 | f2 | TabPFN | 0.751 | 0.797 | -0.046 (-0.066 to -0.026) | 0.002 | < 0.001 | -0.050 | < 0.001 | 0.004 |

**Count of Holm-significant drops out of 32** (`e2_significant_counts.csv`): Part D as published 25, Part D
recomputed with 10,000 resamples 25, size and case matched 26. Every significant difference is a drop (external
lower). **Equalising training size and case numbers does not remove the transfer drop**; the size-matched point
differences are within 0.025 of Part D in every cell. On the NHANES test set the drops are slightly smaller
than in Part D (the internal model now has 4,111 instead of 7,714 people), on the Shanghai test set slightly larger
in several cells. The six cells without a significant drop (Shanghai test: t1 f2 LR, RF, XGBoost; t2 f2 LR, RF,
XGBoost) show no demonstrated difference, not equal performance. Shanghai t2 f1 RF varies strongly between
subsamples (SD over seeds 0.060).

## Experiment 3. Practical value for choosing whom to test (no training)

Saved t2 f2 test predictions; Shanghai 69 DM of 1,762 (3.9%), NHANES 275 of 3,717 (7.4%). CDRS ties are handled by
the expected value under random tie-breaking.

**Sensitivity at 20% testing capacity, model - CDRS** (`e3_capacity_minus_cdrs.csv`; Holm over four models per
dataset):

| dataset | model | sensitivity | CDRS | model - CDRS (95% CI) | p_holm |
|---|---|---|---|---|---|
| Shanghai | LR | 0.507 | 0.461 | +0.046 (-0.070 to +0.167) | 0.79 |
| Shanghai | RF | 0.565 | 0.461 | +0.104 (+0.003 to +0.220) | 0.18 |
| Shanghai | XGBoost | 0.522 | 0.461 | +0.061 (-0.069 to +0.180) | 0.79 |
| Shanghai | TabPFN | 0.551 | 0.461 | +0.090 (-0.017 to +0.209) | 0.32 |
| NHANES | LR | 0.575 | 0.443 | +0.131 (+0.072 to +0.193) | < 0.001 |
| NHANES | RF | 0.535 | 0.443 | +0.091 (+0.026 to +0.161) | 0.007 |
| NHANES | XGBoost | 0.549 | 0.443 | +0.106 (+0.043 to +0.173) | 0.001 |
| NHANES | TabPFN | 0.571 | 0.443 | +0.128 (+0.072 to +0.192) | < 0.001 |

At 20% capacity a model finds about 20 to 22 DM cases per 1,000 people screened in Shanghai (CDRS 18) and 40 to 43
in NHANES (CDRS 33); 9 to 10 people are tested per case found in Shanghai and about 5 in NHANES (`e3_capacity.csv`,
also 10% and 30%).

**Net benefit** (`e3_decision_curve.csv`, figure `figures/e3_decision_curve.pdf`; raw probabilities, descriptive):

| dataset | threshold | LR | RF | XGBoost | TabPFN | test everyone |
|---|---|---|---|---|---|---|
| Shanghai | 5% | 0.0125 (0.0055 to 0.0199) | 0.0116 (0.0037 to 0.0198) | 0.0109 (0.0044 to 0.0178) | 0.0135 (0.0059 to 0.0214) | -0.0114 |
| Shanghai | 10% | 0.0062 (0.0004 to 0.0125) | 0.0061 (-0.0008 to 0.0133) | 0.0047 (-0.0012 to 0.0110) | 0.0052 (-0.0011 to 0.0119) | -0.0676 |
| NHANES | 5% | 0.0433 (0.0356 to 0.0515) | 0.0413 (0.0335 to 0.0494) | 0.0442 (0.0365 to 0.0522) | 0.0436 (0.0359 to 0.0516) | 0.0252 |
| NHANES | 10% | 0.0257 (0.0187 to 0.0329) | 0.0231 (0.0159 to 0.0308) | 0.0277 (0.0207 to 0.0350) | 0.0262 (0.0189 to 0.0338) | -0.0289 |

Every model is above "test everyone" at both thresholds in both datasets (all CIs of the difference above 0). In
Shanghai at 10%, the CI of net benefit includes 0 for RF, XGBoost and TabPFN, so a benefit over "test nobody" is
not shown there. Shanghai XGBoost was trained with oversampling (calibration slope 0.53, A3), so its net benefit is
read with that in mind.

## Independent check

`independent_check.csv` (`14_revision2_3_utility.py independent-check`): 14 headline numbers recomputed with
scikit-learn (`roc_auc_score`, `average_precision_score`) and numpy directly from the saved prediction files and
raw data, without `src/evaluation.py` or `src/revision2.py`.

| quantity | recomputed | reported | abs. difference |
|---|---|---|---|
| E1 t1 clean LR macro AUROC | 0.689618 | 0.689618 | 0 |
| E1 t1 + VAR00001 LR: leaked - clean | 0.158948 | 0.158948 | 0 |
| E1 t1 + ThalussemiaAND TabPFN: leaked - clean | 0.092416 | 0.092416 | 0 |
| E1 t1 + both XGBoost: leaked - clean | 0.200846 | 0.200846 | 0 |
| E1 t1 + ThalussemiaAND RF: leaked - clean DM AUPRC | -0.021864 | -0.021864 | 0 |
| E1 t2 + VAR00001 XGBoost: leaked - clean AUROC | 0.112201 | 0.112201 | 0 |
| E1 dev single-feature AUROC VAR00001, abnormal vs NGR | 0.700733 | 0.700733 | 0 |
| E2 Shanghai test t1 f2 LR: ext - int (mean of 5 seeds) | -0.009158 | -0.009158 | 5e-17 |
| E2 NHANES test t2 f2 TabPFN: ext - int (mean of 5 seeds) | -0.046210 | -0.046210 | 4e-17 |
| E3 NHANES LR sensitivity at 20% | 0.574545 | 0.574545 | 0 |
| E3 Shanghai TabPFN sensitivity at 20% | 0.550725 | 0.550725 | 0 |
| E3 Shanghai CDRS sensitivity at 20% (20,000 random tie-breaks) | 0.461060 | 0.460870 | 0.0002 |
| E3 Shanghai TabPFN net benefit at 5% | 0.013472 | 0.013472 | 0 |
| E3 NHANES XGBoost net benefit at 10% | 0.027681 | 0.027681 | 0 |

The only non-zero difference beyond floating-point rounding is the CDRS value, where the check simulates random tie-breaking
instead of using the exact expectation; 0.0002 is within simulation error.

## Deviations from the plan

1. **Experiment 2 subsampling** was changed to exact Shanghai class counts before the plan was committed and before
   any training (dated note in the plan, at the user's request).
2. **Out-of-memory failures.** The first run started CPU fits (12 workers) and TabPFN at the same time and exceeded
   the Windows commit limit (logs `e1_cpu_failed_oom.log`, `e2_cpu_failed_oom.log`, `e1_tabpfn_failed_oom.log`,
   `e2_tabpfn_stopped.log`). The fits were rerun one after another: CPU with 4 workers, then TabPFN alone. Settings,
   seeds and code were unchanged; only completed, atomically saved checkpoints were reused. One TabPFN fit
   (`t1__f2__tabpfn__i0__tuned__thal`) completed in the first run and was kept. The first Experiment 3 analysis
   failed for the same reason and was rerun with 2 workers.
3. **Bug in the Experiment 2 analysis** (commit 9d21221): when collecting predictions for the output file, the label
   `shanghai` was taken for a seed label because it starts with "s". The run stopped before writing any table; the
   fix only affects which prediction vectors are written to `e2_test_predictions.csv.gz`, not any statistic.
4. Runtime: about 30 min (Experiment 1 CPU), 17 min (Experiment 2 CPU) and about 1 h 40 min (all TabPFN), within the plan's
   estimate.

## Paper claims that must change

The manuscript was not available on this machine; each claim is described in my own words, with the result it rests
on.

1. **Main claim, that undocumented label-derived columns change measured performance more than the choice of
   model.** Keep it, and now support it with the held-out test set, not only development cross-validation: mean gain
   over the four tuned final models +0.088 (`ThalussemiaAND`) and +0.154 (`VAR00001`) t1 macro AUROC, both larger
   than the clean-model spread of 0.006 (a - b CIs above 0, Holm p < 0.001; Experiment 1, `e1_main_claim.csv`). State
   that the test is post hoc. The size of the leakage effect should be reported per column from the test set; the
   development figure of about 0.10 to 0.11 (default LR and XGBoost) understates `VAR00001` (0.14 to 0.16 on test)
   and overstates `ThalussemiaAND` (0.08 to 0.10 on test).
2. **Where the leakage acts.** Any wording that the leaked columns make diabetes detection look better should be
   narrowed: the gain is mostly in separating prediabetes; DM AUPRC rises significantly only for TabPFN in t1 and
   for some models in t2 (Experiment 1, `e1_leaked_minus_clean.csv`).
3. **The single-feature audit as a safeguard against hidden leaks.** The paper's description of the audit (no
   candidate feature above a single-feature AUROC of 0.75, taken as reassurance that no hidden leak remains) must
   change: the two known label-derived columns score 0.61 to 0.70 on the same rule and would not have been flagged,
   although they raise test AUROC by 0.08 to 0.16 (Experiment 1, `e1_single_feature_auroc.csv`). The audit can catch
   near-copies of the label, not partial label information; say so as a limitation.
4. **Leaked columns and model ranking.** If the paper presents a model ranking, add that the ranking changes when a
   leaked column is present (for example XGBoost moves from last to first in t1 with both columns;
   `e1_ranking.csv`), which is part of why undocumented columns matter.
5. **`ThalussemiaAND` across periods.** Any statement that treats this column as a stable laboratory flag must note
   that its rate among people with abnormal glucose halves between the development and test periods (28.8% vs 15.7%),
   cause not established (pre-training check, `e1_leak_check.csv`).
6. **Cross-dataset transfer.** Any explanation of the transfer drop by the larger NHANES training set is not
   supported: with equal training size and equal class counts, 26 of 32 external models still have a significantly
   lower AUROC than the internal model, against 25 of 32 in Part D (Experiment 2, `e2_significant_counts.csv`). The
   drop can be attributed to the data source (population, measurement and period differences together), not to
   sample size. The six cells without a significant drop must not be described as equal performance.
7. **Practical value over CDRS.** Any claim that the models would find more diabetes than CDRS in practice holds for
   NHANES (sensitivity at 20% testing capacity +0.09 to +0.13, all Holm p < 0.01) but is not shown for Shanghai,
   where no model differs significantly after Holm (best: RF +0.104, p_holm 0.18) (Experiment 3,
   `e3_capacity_minus_cdrs.csv`). This sits beside the earlier AUROC result in which LR and TabPFN beat CDRS in
   Shanghai; the AUROC gain does not translate into a demonstrated gain at a fixed testing capacity.
8. **Clinical usefulness.** Any statement of net benefit should name the threshold: all models beat "test everyone"
   at 5% and 10% in both datasets, but in Shanghai at 10% the benefit over testing nobody is not shown for RF,
   XGBoost and TabPFN (CIs include 0; Experiment 3, `e3_decision_curve.csv`). Probabilities were not recalibrated.
