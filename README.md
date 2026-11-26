# Glucose-free diabetes screening with TabPFN

Three-class classification (NGR / prediabetes / DM) of undiagnosed people from routine non-glycemic data, following
`research design.md`. Data: Li et al., *Scientific Data* 13, 652 (2026), [Zenodo 18270337](https://zenodo.org/records/18270337) (CC BY 4.0).

## Structure

| Path | Content |
| --- | --- |
| `src/data.py` | column groups A to G, fixed rules (`prepare`), temporal split, folds, per-fold `Cleaner` |
| `src/modeling.py` | models (CDRS, LR, RF, XGBoost, TabPFN), imbalance strategies, Optuna tuning, cv runner with checkpoints |
| `src/evaluation.py` | metrics, threshold rules, corrected resampled t-test, Holm, DeLong, bootstrap |
| `src/plots.py` | shared figure style |
| `notebooks/01_eda.ipynb` ... `08_final_evaluation.ipynb` | one notebook per experiment stage |
| `data/processed/` | prepared dataset with split and targets, feature settings, fold assignment (from notebook 02) |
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

## Setup and run

```bash
uv venv .venv && uv pip install -r requirements.txt   # macOS: brew install libomp (for xgboost)
cd notebooks
for n in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$n"; done
```

Finished folds are loaded from `results/checkpoints/`, so a rerun only computes what is missing. Stage 5 takes about
1.5 hours on a 10-core laptop with `N_TRIALS = 30`.

**TabPFN.** The weights need a one-time licence: accept it at <https://ux.priorlabs.ai>, then
`export TABPFN_TOKEN=<api key>` and rerun notebooks 03 to 08. Until then every TabPFN run is skipped with a message,
so the current results cover CDRS, LR, RF and XGBoost only.

## Protocol in short

- known diabetics (DMhis = 1) excluded: 5,873 people; groups D to G never used
- development set = first 70% of ids (4,111 people, 10 Feb to 12 Mar 2012), locked test = last 30% (1,762 people)
- stratified 5-fold x 3 on the development set, identical for every run
- all learned preprocessing, resampling, tuning and threshold choice happen inside the training fold
- decision metrics use a rule chosen on inner validation folds (f1 macro); `d_` columns are argmax / 0.5
- random oversampling for i1 (SMOTE-NC cannot handle the missing values that XGBoost and TabPFN keep)

## Results so far (without TabPFN)

Development set, mean over 15 folds, tuned models (stage 5):

| Task | Setting | LR | RF | XGBoost | CDRS |
| --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.730 | 0.726 | 0.736 | - |
| t1 macro auroc | f3 | 0.761 | 0.757 | 0.766 | - |
| t2 auroc | f2 | 0.808 | 0.819 | 0.818 | 0.768 |
| t2 auroc | f3 | 0.852 | 0.853 | 0.869 | - |

Locked test block (stage 8, bootstrap 95% ci):

| Task | Setting | LR | RF | XGBoost | CDRS |
| --- | --- | --- | --- | --- | --- |
| t1 macro auroc | f2 | 0.690 (0.66-0.72) | 0.688 (0.66-0.72) | 0.686 (0.66-0.72) | - |
| t1 DM-vs-rest auroc | f2 | 0.800 (0.75-0.85) | 0.780 (0.73-0.83) | 0.788 (0.73-0.84) | - |
| t1 prediabetes-vs-rest auroc | f2 | 0.608 | 0.616 | 0.609 | - |
| t2 auroc | f2 | 0.788 (0.74-0.84) | 0.753 (0.69-0.81) | 0.738 (0.68-0.80) | 0.712 (0.65-0.78) |
| t2 auroc | f3 | 0.836 (0.78-0.89) | 0.807 (0.75-0.87) | 0.822 (0.76-0.88) | - |

- **Leakage.** WHO 1999 rules reproduce the label for 5,922 / 5,922 records. Adding `VAR00001` or `ThalussemiaAND`
  raises macro auroc by 0.10 to 0.11; the three suspicious columns change it by at most 0.003. No group A/B feature
  exceeds a single-feature auroc of 0.75 (highest: GGT, 0.65 for t3 and 0.73 for t2).
- **RQ1.** Routine labs add 0.02 to 0.06 auroc over f1. HbA1c, glycated albumin and fasting insulin (f3) add a further
  0.03 (t1) to 0.05 (t2), significant on development and test.
- **RQ2.** No model beats LR significantly after Holm correction, on development or test. On test, LR with routine labs
  beats CDRS for DM (+0.076, DeLong p_holm = 0.006); RF and XGBoost do not. Tuning helps LR and XGBoost slightly
  (+0.01 to 0.02), not RF.
- **RQ3.** With 100 to 1,000 training people RF and XGBoost rank better than LR; the auroc gap closes at the full
  fold, while RF keeps a small auprc advantage for DM.
- **Prediabetes** stays barely separable without glucose (test auroc about 0.61). Most three-class errors (24-28%)
  are between neighbouring classes; 1-3% skip a class.
- The test block has lower prevalence (DM 3.9% vs 5.8%), and test auroc drops by 0.04 to 0.05 (t1) and up to 0.08 (t2, trees).

## Open items

- run TabPFN (needs `TABPFN_TOKEN`)
- verify the CDRS points line by line against Zhou et al. (2013); `waist1` is undocumented in the dictionary
- optional: raise `N_TRIALS` to 50 as in the design, add a second dataset
