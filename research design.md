# research design for three-class diabetes classification with tabpfn

Nov 26, 2026 · @Nabhyla

## background

this study asks whether undiagnosed prediabetes and diabetes can be detected from routine non-glycemic data, and how a tabular foundation model (tabpfn) compares with conventional models and an established clinical risk score on this task.

diagnosing diabetes requires a glucose test, usually fasting glucose, an oral glucose tolerance test (ogtt) or hba1c. a model built on anthropometry, blood pressure and routine laboratory results that are already in the record could flag who should be sent for that test. prediabetes is the most useful stage to detect, because lifestyle intervention can still prevent progression. it is also the hardest stage to separate from normal glucose regulation.

the dataset shapes the design in three ways. the label is defined by who 1999 rules on fasting and 2-hour glucose, so a model that sees glucose only relearns a threshold. two undocumented columns turn out to be derived from the label. the diabetes class is small, at 5.2% of the screening population.

tabpfn is a transformer pre-trained on millions of synthetic tabular datasets. it predicts in a single forward pass by treating the training set as context, similar to in-context learning in large language models. it needs no gradient training on the target data and has been reported to work well on small and medium tabular datasets. it has not been tested on imbalanced clinical data where the signal is weak and mostly monotonic.

this work does not claim to introduce tabpfn, imbalance handling or diabetes prediction. it contributes a leakage-free benchmark for glucose-free screening on a recent dataset with no published machine learning baseline.

## research questions

| no | research gap | research question | dimension | experiment |
| --- | --- | --- | --- | --- |
| rq1 | the label is defined by glucose, so it is unknown how far screening can go with less invasive data | how does classification performance vary with the type of clinical data available? | data availability (non-laboratory, routine laboratory, non-fasting glycemic tests) | f1 versus f2 versus f3 with the same models |
| rq2 | tabpfn has not been evaluated on imbalanced clinical data with a weak signal, and this dataset has no machine learning baseline | how does tabpfn compare with conventional models and a clinical risk score? | model (lr, rf, xgboost, tabpfn, cdrs) | all models on f2, each with its best imbalance strategy |
| rq3 | the claim that tabpfn suits small datasets has not been tested on clinical screening data | how does the performance gap between tabpfn and conventional models change with training set size? | training size (100 to full fold) | learning curve on f2 |

imbalance handling and tuning are experimental factors within rq2. feature importance is reported as a supporting analysis.

## novelty

the novelty comes from the dataset, the leakage findings and the evaluation setting. tabpfn and the baselines are existing methods.

| no | component | novelty claim |
| --- | --- | --- |
| 1 | first machine learning baseline on this dataset | the data descriptor reports no ml baseline, and no citing study was found as of october 2026 (check again before submission) |
| 2 | documented label leakage | the label can be recomputed from fasting and 2-hour glucose, and two columns (var00001, thalussemiaand) are derived from it. an ablation shows how much each one inflates performance |
| 3 | glucose-free screening setting | known diabetics are excluded, and every label-defining, glucose-derived or label-derived column is removed |
| 4 | non-tautological glycemic setting | hba1c and glycated albumin are outside the label rule, so adding them tests whether a non-fasting test can stand in for the ogtt |
| 5 | tabpfn against tuned baselines and a clinical score | cdrs needs no training, so it gives any machine learning gain a practical reference point |
| 6 | temporal validation | final results come from a later time block that stays locked until every modelling decision is fixed |

components 2, 3 and 6 matter most, because a plain model comparison on this dataset would likely be judged incremental.

## dataset

the study uses the bimodal diabetes dataset from the department of endocrinology and metabolism, shanghai sixth people's hospital (li j., zheng h., zhou y., …, jiang f., [scientific data 13, 652, 2026](https://doi.org/10.1038/s41597-026-06923-y)). the data are on [zenodo](https://zenodo.org/records/18270337) under cc by 4.0. there are 5,922 records and 190 columns, one row per person, collected from 10 february to 7 april 2012.

### population and target

the 49 people with a known diabetes diagnosis (dmhis = 1) are excluded, because the task is to detect undiagnosed cases. this leaves 5,873 people.

| class | description | count | percentage (%) |
| --- | --- | --- | --- |
| 0 | normal glucose regulation (ngr) | 4,444 | 75.7 |
| 1 | prediabetes | 1,121 | 19.1 |
| 2 | diabetes | 308 | 5.2 |
| total |  | 5,873 | 100 |

the target is pgclass3, defined by who 1999 criteria. diabetes means fasting glucose of at least 7.0 mmol/l or 2-hour ogtt glucose of at least 11.1 mmol/l. prediabetes means impaired fasting glucose (6.1 to 6.9) or impaired glucose tolerance (7.8 to 11.0). applying these rules to fpg, pg2h and dmhis reproduces the label for all 5,922 records.

### feature groups

| group | columns | use |
| --- | --- | --- |
| a. non-laboratory | age, sex, height, weight, bmi, waist, hip, whr, body fat, blood pressure, heart rate, smoking, drinking, tea, disease history, family history of diabetes | f1, f2, f3 |
| b. routine non-glycemic laboratory | liver function and fib-4, lipids, kidney function and egfr, urine albumin, complete blood count, hepatitis markers | f2, f3 |
| c. glycemic tests outside the label rule | hba1c, hplc-hba1c, glycated albumin, fasting insulin, fasting c-peptide | f3 only |
| d. label-defining and glucose-derived | fpg, pg2h, glu, glucose cut-off flags, homa-ir, homa-β, isi, 2-hour insulin and c-peptide | never used |
| e. label versions and label-derived leaks | dm, dmnew3class, pgclass6, dmhis, var00001, thalussemiaand | never used |
| f. post-diagnosis and awareness | retinopathy, neuropathy, diabetic foot, diabetes awareness questionnaire | never used |
| g. redundant derivations | categorical cut-offs of numeric columns, arithmetic duplicates such as glo and idbil | dropped, numeric originals kept |

homa indices are computed from fasting glucose, and 2-hour insulin and c-peptide are measured during the ogtt itself, so all of them belong to group d. fasting insulin and fasting c-peptide are separate measurements and stay in group c.

var00001 equals 9 only when fasting glucose is at least 6.1 mmol/l. thalussemiaand matches the rule "mcv below 80 and abnormal glucose" in 99.7% of people. both columns are therefore derived from the label, although the data dictionary does not say so.

### known data issues

- sex is coded 1 and 2 in the data but 0 and 1 in the dictionary. height and hemoglobin show that 1 is male.
- 330 people have creatinine below 35 µmol/l, which produces 376 egfr values above 200. these values are set to missing.
- 689 people answered 9 (unknown) on all 15 disease-history items. these answers are recoded to missing and marked with one indicator column.
- the paper describes the records as diabetes patients, yet 75.7% are ngr. the cohort looks more like a screening or ogtt-referral population, and no inclusion criteria are published.

## experimental design

the experiment has eight stages.

1. exploratory data analysis
2. preprocessing
3. task and feature setting experiments
4. class imbalance experiments
5. model and tuning experiments
6. data-efficiency experiments
7. explainability analysis
8. final evaluation on the locked test block

### validation scheme

record ids follow the survey date almost exactly (spearman 0.9995). the first 70% of ids form the development set (4,111 people, 10 february to 12 march 2012), and the last 30% form the locked test set (1,762 people, 12 march to 7 april 2012).

model selection, tuning and threshold choice all happen inside the development set, with stratified 5-fold cross-validation repeated 3 times. every run uses the same fold assignment, so results can be compared fold by fold. the locked test set is used once, after every decision is fixed.

the test block has a lower prevalence than the development set (diabetes 3.9% versus 5.8%, prediabetes 15.3% versus 20.7%). this shift is left as it is and reported, because it shows how the models behave on later patients.

### exploratory data analysis

- report records, features and missing values per feature.
- check duplicate ids and the gaps in ids (ids reach 6,571 with 5,922 rows).
- report the class distribution and test whether missingness carries class signal.
- assign every column to groups a to g and record the reason.
- run a single-feature audit (auroc of each feature alone) to catch hidden leaks.
- report feature pairs with an absolute spearman ρ of at least 0.9.

the eda does not modify the source file or drop rows.

### preprocessing

preprocessing has two stages. stage 1 uses fixed rules only, so it is safe to run before the split. stage 2 learns statistics from the data, so it is fitted on each training fold.

| stage | step |
| --- | --- |
| 1. fixed rules | exclude dmhis = 1, recode sex, recode 9 = unknown to missing, fill structural blanks (non-smokers have 0 smoking years), set implausible values to missing, drop groups d to g |
| 2. fitted per fold | drop columns over 50% missing and binary columns with fewer than 10 minority cases, keep one of each pair with an absolute spearman ρ of at least 0.95, keep either percentages or counts of the white-cell differential, log-transform skewed columns, impute with the training median or mode |

tabpfn and xgboost receive the data without imputation, because both handle missing values natively.

### task and feature setting experiments

| id | task | classes |
| --- | --- | --- |
| t1 | three-class glycemic status | ngr, prediabetes, diabetes |
| t2 | diabetes versus not diabetes | diabetes against ngr and prediabetes |
| t3 | any abnormality versus ngr | prediabetes or diabetes against ngr |

t1 is the main task. t2 and t3 show where the signal lies, since a three-class score can hide that one class is detectable while another is not.

| id | feature setting | groups used |
| --- | --- | --- |
| f1 | non-laboratory | a |
| f2 | combined, without glycemic tests (main setting) | a + b |
| f3 | with non-fasting glycemic tests | a + b + c |
| cdrs | clinical score components | age, sex, bmi, waist, systolic pressure, family history |

f2 gives the main result. f3 is not a tautology, because hba1c, glycated albumin and fasting insulin are outside the who 1999 rule. it tests whether one non-fasting test plus routine data can approximate the ogtt result. label-defining glucose (group d) is never used, because a model with it would only recover the threshold rule.

### class imbalance experiments

| id | handling | method | applicable models |
| --- | --- | --- | --- |
| i0 | none | original distribution | all |
| i1 | oversampling | random oversampling, or smote-nc for mixed features | lr, rf, xgboost, tabpfn |
| i2 | undersampling | random undersampling | lr, rf, xgboost, tabpfn |
| i3 | cost-sensitive | balanced class weights (lr, rf) or sample weights (xgboost) | lr, rf, xgboost |
| i4 | threshold tuning | class thresholds or probability weights chosen on inner validation folds to maximize f1 macro | all |

tabpfn has no native class weighting, so i3 does not apply to it and i4 serves as its cost-sensitive equivalent. resampling also changes the context that tabpfn conditions on, which is discussed with the results. in the untuned baseline, class weighting moved the decision threshold but barely changed auroc, so i4 is expected to give most of the benefit at the lowest cost.

resampling happens only inside training folds.

### model and tuning experiments

| id | model | family | default | tuned search space |
| --- | --- | --- | --- | --- |
| m0 | cdrs | clinical score | published points, cut-off 25 | not fitted (t2 and t3 only) |
| m1 | logistic regression | linear | l2, c = 1, standardized inputs | c, penalty (l1, l2, elastic net) |
| m2 | random forest | bagging trees | 500 trees | max\_depth, min\_samples\_leaf, max\_features, n\_estimators |
| m3 | xgboost | boosting | library defaults | learning\_rate, max\_depth, n\_estimators, subsample, colsample\_bytree, min\_child\_weight, reg\_lambda |
| m4 | tabpfn | tabular foundation model | library defaults | n\_estimators (ensemble size), softmax\_temperature |

hyperparameters are tuned with optuna (a fixed budget, for example 50 trials) inside an inner cross-validation of each training fold. the tuning objective is log loss, which rewards well-estimated probabilities. thresholds for f1 macro are chosen afterwards on the inner validation folds. tuning on f1 directly would mix model quality with threshold choice.

cdrs points must be checked line by line against zhou et al. (2013) before reporting.

### priority of runs

the full grid (3 tasks × 3 feature settings × 5 imbalance strategies × 4 models × 2 tuning modes) is too large to run completely. it is run in this order.

1. all tasks, f1 and f2, i0 and i3, default models (done except for tabpfn).
2. tabpfn on the same configurations.
3. i1, i2 and i4 on t1 and t2 with f2.
4. tuning for the best imbalance strategy per model.
5. f3 for the best configuration per model.

### data-efficiency experiments

| id | training size | notes |
| --- | --- | --- |
| l1 | 100 | about 6 diabetes cases, report per-class counts |
| l2 | 250 |  |
| l3 | 500 |  |
| l4 | 1,000 |  |
| l5 | 2,000 |  |
| l6 | full training fold | about 3,300 records |

each size is drawn by stratified subsampling from the training fold, repeated with several seeds, and evaluated on the untouched validation fold. this experiment uses t1 and t2, f2, i0 and default models.

### explainability analysis

- remove the collinear white-cell indices first, since they make coefficients and importances unstable between folds.
- compute shap values (or permutation importance) for the best configuration of each model on f2.
- report per-class rankings, with a focus on prediabetes and diabetes.
- report how stable the top features are across folds and how far the models agree.

## evaluation metrics

there are two primary metrics because they answer different questions. auprc and auroc measure how well a model ranks people by risk, independent of any threshold. f1 macro at a threshold chosen on validation folds measures how good the final yes-or-no decisions are.

f1 at a fixed threshold of 0.5 (or argmax for three classes) is not used as a main result. with only 5.2% diabetes, that number mostly reflects where the threshold happens to fall, which is why the untuned three-class baseline reaches only about 0.42.

| metric | role | notes |
| --- | --- | --- |
| auprc per class, macro auroc (one-vs-rest) | primary, ranking | auprc is more informative than auroc for the rare diabetes class |
| f1 macro at tuned threshold | primary, decision | threshold chosen on inner validation folds only |
| recall and precision per class | primary, decision | diabetes and prediabetes reported separately |
| balanced accuracy | secondary | mean per-class recall |
| sensitivity at 80% specificity | secondary | a rough picture of screening use, comparable with cdrs |
| accuracy | secondary | always shown next to the 75.7% majority baseline |
| confusion matrix | secondary | normalized by true class |
| brier score and calibration curve | secondary | resampling and class weights distort probabilities |
| quadratic weighted kappa | optional | penalizes errors between neighbouring classes less, since the classes are ordered |

### statistical testing

- results on the development set are reported as mean ± standard deviation over 15 folds (5 folds × 3 repeats).
- paired comparisons (f2 versus f1, each model versus logistic regression, the best model versus cdrs) use the corrected resampled t-test of nadeau and bengio, because overlapping folds are not independent.
- holm correction is applied when several comparisons are made on the same task.
- on the locked test set, every metric gets a bootstrap 95% confidence interval, and auroc differences between the final models are tested with delong's test.

## anti-leakage protocol

the protocol covers two kinds of leakage. one is label leakage through features. the other is information from validation or test data reaching the model.

1. fix the feature groups (a to g) from the data dictionary and the leakage audit before any modelling, and never change them based on results.
2. exclude people with a known diabetes diagnosis.
3. create the temporal split once and lock the test block.
4. fit all learned preprocessing (column filtering, transforms, imputation, scaling) on the training fold only, inside one pipeline.
5. apply oversampling or undersampling on the training fold only.
6. choose hyperparameters and thresholds with an inner cross-validation on the training fold.
7. evaluate each validation fold with its original class distribution.
8. evaluate on the locked test block once, after every decision is fixed.

### leakage evidence reported in the paper

- label reconstruction. who 1999 rules on fpg, pg2h and dmhis reproduce the label for 5,922 of 5,922 records.
- ablation. adding thalussemiaand or var00001 back raises macro auroc by 0.09 to 0.13, far above the fold-to-fold variation of 0.01 to 0.02. three suspicious columns (thalussemiaor, thalussemiahplc, dmhighrisk) change it by at most 0.008 and stay dropped.
- single-feature audit. no remaining feature reaches a single-feature auroc above 0.75 (the highest is ggt at 0.65), and missingness carries no class signal.

## result analysis

the analysis explains why the results look the way they do, instead of restating values from the tables.

- explain the gap between diabetes and prediabetes detection. prediabetes is defined by a narrow glucose band just above normal, while the non-glycemic profile changes gradually, so the two classes overlap.
- explain what routine laboratory results add (f2 versus f1), and why tree models gain more from them than logistic regression.
- explain whether machine learning beats cdrs, which uses almost the same non-laboratory information without any training.
- explain how much hba1c adds (f3), and where hba1c and the ogtt disagree.
- explain whether tabpfn differs from the baselines, and at which training size any difference appears or disappears.
- explain which imbalance strategies change the ranking and which only move the threshold.
- analyse errors between neighbouring classes separately from errors that skip a class.
- compare development and locked test results, and explain any drop in terms of the prevalence shift.
- check the top features against known risk factors such as age, waist, blood pressure, ggt and alt.

## expected contribution

the expected contribution is a leakage-free benchmark of glucose-free diabetes screening on a new dataset, comparing tabpfn, tuned baselines and a clinical score under temporal validation.

the untuned development results already point to the likely findings. diabetes can be ranked moderately well without glucose (auroc about 0.80 with routine labs, 0.77 for cdrs). prediabetes cannot be separated from ngr in a useful way (auroc at most 0.64). routine labs add about 0.03 to 0.06 auroc.

the study is expected to show

- how far routine non-glycemic data can go for each glycemic class,
- whether tabpfn or any tuned model beats a clinical score that needs no training,
- how much one non-fasting glycemic test adds, and
- how much the undocumented leaks would have inflated a naive study.

a negative result, where tabpfn performs the same as logistic regression, is still publishable if the protocol is rigorous. the introduction should state that either outcome answers the research questions.

## recommendations for a q2 submission

the leakage work is the strongest part of the study and is already done. the weakest point is the three-class headline, because prediabetes is barely separable without glucose. the paper should report all three tasks, let the diabetes-versus-rest result carry the screening claim, and present the three-class result as the limit of glucose-free screening.

| priority | recommendation | why it matters | status |
| --- | --- | --- | --- |
| must | run tabpfn on the existing configurations | it is the model the paper is about | not started |
| must | tune models and choose thresholds in nested cv | the current comparison uses defaults and argmax | not started |
| must | paired statistical tests with correction | most current gaps are one to two standard deviations | not started |
| must | evaluate once on the locked test block, with confidence intervals and calibration | development results alone are optimistic | not started |
| must | verify cdrs points against zhou et al. (2013) | a wrong clinical baseline invalidates the comparison | not started |
| should | learning curve over training size | the small-data claim for tabpfn needs direct evidence | not started |
| should | f3 setting with hba1c and glycated albumin | adds a clinically meaningful glycemic comparison that is not tautological | not started |
| should | one generalization dataset (see below) | a single centre from 2012 limits the claims | not started |
| could | add catboost or lightgbm | reviewers often ask for the strongest boosting baseline | optional |

### is generalization to another dataset needed?

it is recommended for q2, in a clearly defined form. the temporal test block counts as internal validation only.

| option | what it means | claim it supports | feasibility |
| --- | --- | --- | --- |
| external validation | train on the shanghai cohort and test on another cohort without retraining | the model transfers to a new population | low, because both cohorts need the same features and label rule |
| multi-dataset benchmark | repeat the same protocol on one or two other three-class datasets | the model comparison holds beyond one dataset | realistic |

the multi-dataset benchmark is the realistic choice, and the paper should not call it external validation. candidates to check (confirm size, licence and label definition first) are listed below.

- nhanes, with ngr, prediabetes and diabetes derived from fpg and the ogtt where available. its laboratory data are close to groups a and b, so it is the closest match, but building the labels takes work.
- cdc brfss diabetes health indicators, three-class version. it is survey-only, so it matches setting f1, and it is far larger than the tabpfn context limit, which suits the learning curve.
- the iraqi diabetes dataset on mendeley data (about 1,000 records, classes n, p and y). it is small, but its labels involve hba1c, so the same leakage checks apply.

if the course deadline is close, finish the single-dataset study with all must items first, and add the second dataset before journal submission.
