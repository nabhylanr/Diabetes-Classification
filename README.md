# Glucose-free diabetes screening with TabPFN

Three-class classification (NGR / prediabetes / DM) of undiagnosed people from routine non-glycemic data, following
`research design.md`. Data: Li et al., *Scientific Data* 13, 652 (2026), [Zenodo 18270337](https://zenodo.org/records/18270337) (CC BY 4.0).

## Licences

The code is released under the MIT licence (`LICENSE`). The licence does not cover the data, which keep their own
terms and are not redistributed here:

| Dataset | Source | Terms |
| --- | --- | --- |
| Main ("Shanghai") dataset | "Diabetes and its complications research dataset", Li, Zheng, Zhou and Jiang, Zenodo, [doi:10.5281/zenodo.18270337](https://zenodo.org/records/18270337) | Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)), as stated on the Zenodo record |
| NHANES 2005-2016 | National Center for Health Statistics, [NHANES](https://wwwn.cdc.gov/nchs/nhanes/default.aspx) | [NCHS Data User Agreement](https://www.cdc.gov/nchs/data_access/restrictions.htm): use for statistical reporting and analysis only, no attempt to identify any person, no linking with individually identifiable data, no research on re-identification |
| Chen cohort (further dataset) | Chen, Zhang, Yuan et al., "Data from: Association of body mass index and age with incident diabetes in Chinese adults: a population-based cohort study", Dryad, [doi:10.5061/dryad.ft8750v](https://doi.org/10.5061/dryad.ft8750v) | CC0 public domain dedication, which Dryad applies to all published datasets ([Dryad terms](https://datadryad.org/terms)); the record itself names no licence |
| Iraqi dataset (IPDD, further dataset) | Rashid, "Diabetes Dataset", Mendeley Data, V1, [doi:10.17632/wj9rwkp9c2.1](https://doi.org/10.17632/wj9rwkp9c2.1) | Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)), as stated on the Mendeley Data record |

## Structure

| Path | Content |
| --- | --- |
| `src/data.py` | column groups A to G, fixed rules (`prepare`), temporal split, folds, per-fold `Cleaner` |
| `src/modeling.py` | models (CDRS, LR, RF, XGBoost, TabPFN), imbalance strategies, Optuna tuning, cv runner with checkpoints |
| `src/evaluation.py` | metrics, threshold rules, corrected resampled t-test, Holm, DeLong, bootstrap |
| `src/plots.py` | shared figure style |
| `src/nhanes.py` | second dataset: NHANES 2005-2016 OGTT subsample (download, WHO 1999 label, groups A/B/C, cycle split) |
| `src/revision.py`, `src/revision2.py` | helpers of the post hoc revision experiments (final-fit wrapper, calibration, bootstrap p, shared resample indices, testing capacity, net benefit) |
| `notebooks/13_revision_*.py` | revision experiments A to E (post hoc), summary in `results/13_revision/SUMMARY.md` |
| `notebooks/14_revision2_*.py` | revision 2 experiments 1 to 3 (post hoc), plan and summary in `results/14_revision2/` |
| `notebooks/01_eda.ipynb` ... `08_final_evaluation.ipynb` | one notebook per experiment stage |
| `data/processed/` | prepared dataset with split and targets, feature settings, fold assignment (from notebook 02) |
| `data/processed/nhanes*` | prepared NHANES data and feature settings (`python -c "from src import nhanes; nhanes.build()"`); raw XPT files in `data/raw/nhanes/` (git-ignored) |
| `results/<stage>/` | every table (csv) and figure (png) of that stage |
| `results/checkpoints/` | one file per run and fold, shared by all notebooks (git-ignored) |

| Stage | Notebook | Main outputs |
| --- | --- | --- |
| 1 | `01_eda` | missingness, id checks, class distribution, label reconstruction, groups A-G, single-feature audit, correlated pairs |
| 2 | `02_preprocessing` | fixed rules, locked temporal split, 5-fold x 3 folds, leakage ablation |
| 3 | `03_task_feature` | t1/t2/t3 x f1/f2/f3 x models x {i0, i3}, CDRS; RQ1 tests |
| 4 | `04_imbalance` | i0-i4 on t1 and t2 (f2); `best_imbalance.csv` |
| 5 | `05_model_tuning` | default vs tuned (nested Optuna, log loss), f3 for the best configuration; RQ2 tests; `final_configs.csv` |
| 6 | `06_data_efficiency` | learning curves 100 to full fold; RQ3 |
| 7 | `07_explainability` | SHAP per class, permutation importance, fold stability, model agreement |
| 8 | `08_final_evaluation` | locked test block, bootstrap ci, DeLong, calibration, confusion, dev vs test |
| 9 | `09_nhanes` | stages 3, 5, 6 and 8 on NHANES 2005-2016 (dev 2005-2012, test 2013-2016); imbalance i0 vs i3 chosen from stage 3; `RUN_TABPFN=0` skips TabPFN |
| 13 | `13_revision_00_setup.py`, `_A5_corrections`, `_A_test_metrics`, `_B_learning_curves`, `_C_f1_vs_f2`, `_D_cross_dataset`, `_D2_comparisons`, `_E_bootstrap_p`, `_Z_summary`, `_Z_summary_d` | post hoc revision: test metrics and calibration (A), learning curves against tuned baselines (B), f1 vs f2 on test (C), cross-dataset Shanghai <-> NHANES (D); `results/13_revision/` (`SUMMARY.md`, `D_cross_dataset/d_analysis_plan.md`) |
| 14 | `14_revision2_1_leakage_test.py`, `_2_size_matched.py`, `_3_utility.py` | post hoc revision 2: leakage effect on the Shanghai test set, transfer with equal training size and case numbers, testing capacity and decision curves; `results/14_revision2/` (`analysis_plan.md`, `SUMMARY.md`) |

## Setup and run

```bash
uv venv .venv && uv pip install -r requirements.txt   # macOS: brew install libomp (for xgboost)
cd notebooks
for n in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$n"; done
```

Finished folds are loaded from `results/checkpoints/`, so a rerun only computes what is missing. Stage 5 takes about
1.5 hours on a 10-core laptop with `N_TRIALS = 30`.

**Pinned versions and GPU.** `requirements.txt` pins the versions of `results/13_revision/environment.txt` (Python
3.12.2). The PyPI `torch` wheel is the CPU build. The TabPFN runs used the CUDA 13.2 build on an RTX 3060; install it
after the requirements with `uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`, then
check `python -c "import torch; print(torch.cuda.is_available())"`. Without a GPU TabPFN runs on the CPU, much more
slowly.

**TabPFN.** The weights need a one-time licence: accept it at <https://ux.priorlabs.ai>, then
`export TABPFN_TOKEN=<api key>` and rerun notebooks 03 to 08. Without the token every TabPFN run is skipped with a
message. TabPFN (v3.5, tabpfn 10.2.0) ran on an RTX 3060 with CUDA torch, using `N_TRIALS_TABPFN = 30`, the same tuning
budget as the other models. Notebooks 03 to 08 took about 8 hours, most of it in stage 5.

## Protocol in short

- known diabetics (DMhis = 1) excluded: 5,873 people; groups D to G never used
- development set = first 70% of ids (4,111 people, 10 Feb to 12 Mar 2012), locked test = last 30% (1,762 people)
- stratified 5-fold x 3 on the development set, identical for every run
- all learned preprocessing, resampling, tuning and threshold choice happen inside the training fold
- decision metrics use a rule chosen on inner validation folds (f1 macro); `d_` columns are argmax / 0.5
- random oversampling for i1 (SMOTE-NC cannot handle the missing values that XGBoost and TabPFN keep)

## Model configurations

Codes: tasks t1 = NGR / prediabetes / DM, t2 = DM vs rest, t3 = prediabetes or DM vs NGR. Feature settings f1 = group A
(non-lab, 42 columns), f2 = A + B (routine labs, 93), f3 = A + B + C (HbA1c, HPLC, glycated albumin, fasting insulin,
fasting C-peptide, 98); counts are before the per-fold `Cleaner`, which leaves about 73 columns for f2. Imbalance
i0 = none, i1 = random oversampling, i2 = random undersampling, i3 = balanced class or sample weights,
i4 = i0 with the tuned decision rule.

Final configurations (`results/05_model_tuning/final_configs.csv`, used in stages 5, 7 and 8). The imbalance strategy
is the stage 4 winner on f2 by tuned macro f1.

| Model | Imbalance t1 | Imbalance t2 | Tuning | Missing values | Other |
| --- | --- | --- | --- | --- | --- |
| LR | i0 | i0 | Optuna, 30 trials | median / mode imputation | standard scaling |
| RF | i1 | i0 | Optuna, 30 trials | median / mode imputation | - |
| XGBoost | i0 | i1 | Optuna, 30 trials | native | `tree_method="hist"` |
| TabPFN | i0 | i0 | Optuna, 30 trials | native | v3.5; i3 not available (no class weights) |
| CDRS | - | - | none (fixed points) | - | t2 only, 6 columns, default cut-off 25 |

Every model runs behind the per-fold `Cleaner` (drops WBC counts, columns with > 50% missing, rare binaries and one of
each Spearman >= 0.95 pair; log1p for skewed columns) and gets a decision rule tuned on inner folds (`t_` metrics).

Tuning: Optuna TPE, nested on an inner 3-fold, objective log loss, near-default configuration as the first trial.
Typical values are medians over the 60 tuned fits (`results/05_model_tuning/tuned_params.csv`).

| Model | Search space | Default | Typical tuned value |
| --- | --- | --- | --- |
| LR | C 0.001-10 (log), penalty l1 / l2 / elasticnet (l1_ratio 0.1-0.9) | C = 1, l2 | C about 0.05; l1 24x, l2 19x, elasticnet 17x |
| RF | n_estimators 100-600, max_depth 3-20, min_samples_leaf 1-50, max_features 0.05-0.8 | 500 trees | 500 trees, depth 18, leaf 1, max_features 0.18 |
| XGBoost | learning_rate 0.01-0.3, max_depth 2-8, n_estimators 50-600, subsample 0.5-1, colsample_bytree 0.3-1, min_child_weight 1-50, reg_lambda 0.1-50 | library defaults | 350 trees, depth 5, learning_rate 0.027, subsample 0.69, colsample 0.62 |
| TabPFN | n_estimators 1 / 2 / 4 / 8, softmax_temperature 0.5-1.5 | v3.5 defaults | 4 to 8 estimators, temperature about 1.0 |

Configurations in the other stages:

| Stage | Features | Imbalance | Tuning |
| --- | --- | --- | --- |
| 3 task x feature | f1, f2, f3 (t1, t2, t3; CDRS on t2, t3) | i0 and i3 (TabPFN i0 only) | default |
| 4 imbalance | f2 | i0 to i4 (TabPFN i0, i1, i2, i4) | default |
| 5 tuning | f2, f3 | stage 4 winner | default and tuned |
| 6 data efficiency | f2, 5 folds of repeat 0, no decision rule | i0 | default |
| 7 explainability | f2, 5 folds of repeat 0 | final configuration | tuned |
| 8 final evaluation | f2, f3 | final configuration | tuned, refit on the whole development set |

## Results so far

> **Superseded by `results/13_revision/` part B.** This section describes learning curves against *default*
> baselines; part B repeats them against tuned baselines (`results/13_revision/SUMMARY.md`). The post hoc revision
> results are in `results/13_revision/SUMMARY.md` and `results/14_revision2/SUMMARY.md`.

TabPFN was added after the other models had already been evaluated on the locked test block. The configurations of
CDRS, LR, RF and XGBoost were not changed (their checkpoints were reused, and their development and test numbers
below are identical to the run without TabPFN). The test block has therefore been used once per model, but not once in
total. Holm-corrected p values now include the TabPFN comparisons, so some of them moved slightly.

Development set, mean over 15 folds, tuned models (stage 5). The best imbalance strategy for TabPFN is i0 on both tasks.

| Task | Setting | LR | RF | XGBoost | TabPFN | CDRS |
| --- | --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.730 | 0.726 | 0.736 | 0.749 | - |
| t1 macro auroc | f3 | 0.761 | 0.757 | 0.766 | 0.785 | - |
| t2 auroc | f2 | 0.808 | 0.819 | 0.818 | 0.837 | 0.768 |
| t2 auroc | f3 | 0.852 | 0.853 | 0.869 | 0.884 | - |

Locked test block (stage 8, bootstrap 95% ci):

| Task | Setting | LR | RF | XGBoost | TabPFN | CDRS |
| --- | --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.690 (0.66-0.72) | 0.688 (0.66-0.72) | 0.686 (0.66-0.72) | 0.693 (0.66-0.73) | - |
| t1 macro auroc | f3 | 0.708 (0.68-0.74) | 0.705 (0.67-0.74) | 0.703 (0.67-0.73) | 0.714 (0.68-0.74) | - |
| t1 DM-vs-rest auroc | f2 | 0.800 (0.75-0.85) | 0.780 (0.73-0.83) | 0.788 (0.73-0.84) | 0.789 (0.73-0.84) | - |
| t1 prediabetes-vs-rest auroc | f2 | 0.608 | 0.616 | 0.609 | 0.619 | - |
| t2 auroc | f2 | 0.788 (0.74-0.84) | 0.753 (0.69-0.81) | 0.738 (0.68-0.80) | 0.790 (0.74-0.84) | 0.712 (0.65-0.78) |
| t2 auroc | f3 | 0.836 (0.78-0.89) | 0.807 (0.75-0.87) | 0.822 (0.76-0.88) | 0.838 (0.78-0.89) | - |

- **Leakage.** WHO 1999 rules reproduce the label for 5,922 / 5,922 records. Adding `VAR00001` or `ThalussemiaAND`
  raises macro auroc by 0.10 to 0.11; the three suspicious columns change it by at most 0.003. No group A/B feature
  exceeds a single-feature auroc of 0.75 (highest: GGT, 0.65 for t3 and 0.73 for t2).
- **RQ1.** Routine labs add 0.02 to 0.06 auroc over f1. HbA1c, glycated albumin and fasting insulin (f3) add a further
  0.03 (t1) to 0.05 (t2), significant on development and test.
- **RQ2.** On development, TabPFN is the only model that beats LR after Holm correction: +0.019 macro auroc on t1
  (better in 15/15 folds, p_holm = 0.001) and +0.029 auroc on t2 (15/15, p_holm = 0.017). It also has a higher DM auprc
  on t1 (+0.051, p_holm = 0.019) and a lower log loss. RF and XGBoost do not beat LR. On test, none of the gaps to LR is
  significant: TabPFN - LR is +0.003 (t1 macro auroc, bootstrap p_holm = 1.0), -0.012 (t1 DM-vs-rest, DeLong
  p_holm = 0.92) and +0.002 (t2, p_holm = 1.0). On test, LR and TabPFN with routine labs beat CDRS for DM (+0.076,
  p_holm = 0.008, and +0.078, p_holm = 0.001); RF and XGBoost do not. Tuning helps LR and XGBoost slightly
  (+0.01 to 0.02). It does not help RF, and does not help TabPFN at all (diff at most 0.001, p_holm = 1.0).
- **RQ3.** TabPFN (default, i0, f2) ranks better than every baseline at every training size from 100 to the full fold.
  The gap to LR shrinks as the training set grows: macro auroc on t1 goes from +0.073 at 100 people (+0.078 at 250)
  to +0.028 at the full fold, and auroc on t2 from +0.078 to +0.050 (peak +0.096 at 250). The gap to RF stays about
  constant (+0.015 to +0.029) and the gap to XGBoost shrinks only slightly (t1 +0.046 to +0.034). For DM auprc, TabPFN
  is level with RF at 100 to 250 people (t2: -0.001 and +0.011) and pulls ahead with more data (+0.048 at the full
  fold). The full-fold point uses 5 folds of repeat 0; the subsample sizes use 5 folds x 3 seeds.
- **Dev vs test for TabPFN.** TabPFN loses the most auroc of all models on t1 (-0.057 for f2, -0.071 for f3). On t2 its
  loss (-0.047) is similar to the trees' and larger than LR's (-0.020), so its development advantage over LR does not
  carry over to the later time block.
- **Prediabetes** stays barely separable without glucose (test auroc about 0.61). Most three-class errors (21-28%)
  are between neighbouring classes; 1-4% skip a class.
- The test block has lower prevalence (DM 3.9% vs 5.8%), and test auroc drops by 0.04 to 0.07 (t1) and up to 0.08 (t2, trees).

## NHANES results (stage 9)

Stages 3, 5, 6 and 8 repeated on NHANES 2005-2016 (`notebooks/09_nhanes.ipynb`, outputs in `results/09_nhanes/`), with
the same protocol, `N_TRIALS = N_TRIALS_TABPFN = 30` and TabPFN on the RTX 3060. The run took about 22 hours (a TabPFN
fold is about 5x slower than on the main dataset). The label of each cycle uses that cycle's own fasting and 2-hour
glucose values. The CDC regression equations that align glucose between cycles are not applied.

Population (`population.txt`): 18,267 people in the OGTT subsample, 13,836 with OGTT and fasting glucose, 11,587 aged
18+, 11,556 not pregnant, 11,431 without diabetes diagnosis, insulin or pills. WHO 1999: NGR 8,008, prediabetes 2,516,
DM 907. Feature settings: f1 30 columns, f2 72, f3 74 (f3 adds only HbA1c and fasting insulin).

| Split | Cycles | NGR | Prediabetes | DM | All |
| --- | --- | --- | --- | --- | --- |
| development | 2005-2012 | 5,421 | 1,661 | 632 (8.2%) | 7,714 |
| test | 2013-2016 | 2,587 | 855 | 275 (7.4%) | 3,717 |

Imbalance strategy (`best_imbalance.csv`, stage 3, f2, default, by tuned macro f1): LR, RF and XGBoost use i3 on t1
and i0 on t2; TabPFN uses i0 on both.

Development set, mean over 15 folds, tuned models (stage 5):

| Task | Setting | LR | RF | XGBoost | TabPFN | CDRS |
| --- | --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.784 | 0.784 | 0.787 | 0.809 | - |
| t1 macro auroc | f3 | 0.818 | 0.822 | 0.826 | 0.846 | - |
| t2 auroc | f2 | 0.851 | 0.839 | 0.846 | 0.858 | 0.778 |
| t2 auroc | f3 | 0.904 | 0.898 | 0.905 | 0.913 | - |

Test block (stage 8, bootstrap 95% ci):

| Task | Setting | LR | RF | XGBoost | TabPFN | CDRS |
| --- | --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.747 (0.73-0.76) | 0.751 (0.74-0.77) | 0.754 (0.74-0.77) | 0.776 (0.76-0.79) | - |
| t1 macro auroc | f3 | 0.799 (0.79-0.81) | 0.798 (0.78-0.81) | 0.808 (0.79-0.82) | 0.826 (0.81-0.84) | - |
| t1 DM-vs-rest auroc | f2 | 0.799 (0.78-0.82) | 0.795 (0.77-0.82) | 0.792 (0.77-0.82) | 0.813 (0.79-0.84) | - |
| t1 prediabetes-vs-rest auroc | f2 | 0.659 | 0.690 | 0.697 | 0.726 | - |
| t2 auroc | f2 | 0.803 (0.78-0.83) | 0.784 (0.76-0.81) | 0.802 (0.78-0.83) | 0.809 (0.79-0.83) | 0.748 (0.72-0.78) |
| t2 auroc | f3 | 0.881 (0.86-0.90) | 0.872 (0.85-0.89) | 0.884 (0.86-0.90) | 0.892 (0.87-0.91) | - |

- **RQ1.** Routine labs add 0.024 to 0.040 macro auroc over f1 on t1 and 0.031 to 0.055 auroc on t2 (stage 3, default,
  15/15 folds, p_holm <= 0.002). HbA1c and fasting insulin (f3) add a further 0.035 to 0.039 (t1) and 0.052 to 0.059
  (t2) for the tuned models, and on test 0.047 to 0.054 macro auroc (t1) and 0.078 to 0.089 auroc (t2), all
  p_holm < 0.001.
- **RQ2.** On development, TabPFN is again the only model that beats LR on t1: +0.025 macro auroc (15/15 folds,
  p_holm < 0.001), +0.040 DM auprc (15/15, p_holm = 0.003) and -0.200 log loss. On t2 the gap is smaller and not
  significant: +0.007 auroc (13/15, p_holm = 0.32), +0.024 auprc (p_holm = 0.10); only its log loss is lower
  (-0.006, p_holm = 0.017). RF and XGBoost do not beat LR. Unlike the main dataset, the t1 gap holds on test: TabPFN
  - LR is +0.028 macro auroc (bootstrap ci 0.021-0.036, p_holm < 0.001) and +0.014 DM-vs-rest auroc (DeLong
  p_holm = 0.016) with f2, and +0.027 and +0.017 (p_holm < 0.001 and 0.001) with f3. On t2 it is +0.006 (f2,
  p_holm = 0.61) and +0.011 (f3, p_holm = 0.058). Every model with routine labs beats CDRS for DM, on development
  (+0.061 to +0.080, p_holm < 0.001) and on test (+0.036 to +0.061, p_holm <= 0.036). Tuning helps XGBoost
  (+0.015 to +0.029 auroc, p_holm <= 0.003) and LR slightly on t1 f2 (+0.003, p_holm = 0.010). It does not help RF,
  and does not help TabPFN at all (auroc diff at most 0.0005, p_holm >= 0.91).
- **RQ3.** TabPFN (default, i0, f2) ranks better than every baseline at every training size. The gap to LR shrinks
  much more than on the main dataset: macro auroc on t1 goes from +0.075 at 100 people (+0.084 at 250) to +0.015 at
  2,000 and +0.007 at the full fold (6,171 people), auroc on t2 from +0.061 (+0.085 at 250) to +0.010. The gap to
  RF stays about constant (t1 +0.019 to +0.026, t2 +0.028 to +0.044) and the gap to XGBoost shrinks only slightly
  (t1 +0.048 to +0.034). For DM auprc on t1 TabPFN leads LR by +0.069 to +0.091 up to 500 people and by +0.034 at the
  full fold. Stage 6 uses i0 and default settings for every model, so the full-fold LR gap differs from stage 5 (i3).
- **Dev vs test.** Every model loses auroc on the later cycles: t1 -0.033 to -0.036 (f2) and -0.018 to -0.024 (f3),
  t2 -0.043 to -0.055 (f2) and -0.021 to -0.026 (f3), CDRS -0.030. TabPFN's loss is in that range (t1 -0.033, t2
  -0.049 for f2), unlike the main dataset, where it lost the most on t1.
- **Prediabetes** is easier to separate than in the main data (test auroc 0.66 to 0.73 for f2, TabPFN highest). Most
  three-class errors (25-33%) are between neighbouring classes; 1-5% skip a class. Prevalence shifts little between
  the blocks (DM 8.2% vs 7.4%, prediabetes 21.5% vs 23.0%).
- **Compared with the main dataset.** The pattern is the same: routine labs and then f3 add auroc for every model,
  tuning does not help TabPFN, RF and XGBoost do not beat LR, and TabPFN is the best model on development, with its
  largest advantage at small training sizes. The differences: in NHANES, TabPFN's t1 lead over LR is larger on
  development (+0.025 vs +0.019) and carries over to test (+0.028 vs +0.003), while its t2 lead is smaller (+0.007 vs
  +0.029) and not significant on either block. RF and XGBoost also beat CDRS on test, which they did not on the main
  dataset. With almost twice as much training data per fold (6,171 vs 3,289), the learning-curve gap to LR is almost
  closed at the full fold. NHANES has a different population (United States,
  higher prevalence, smaller f3) and a cycle split instead of a date split, so the two results do not test exactly the
  same thing.

## Open items

- interpret the TabPFN dev/test gap (largest dev-to-test drop on t1). Calibration is not the cause: on test its Brier score and log loss are level with LR (t1 f2 0.312 vs 0.310, t2 f2 0.034 vs 0.033), so the loss is in ranking
- verify the CDRS points line by line against Zhou et al. (2013); `waist1` is undocumented in the dictionary
- optional: raise `N_TRIALS` to 50 as in the design
