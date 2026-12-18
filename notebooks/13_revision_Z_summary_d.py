"""Part D section and claims for SUMMARY.md, read only from the Part D CSV tables (post hoc).

Loaded by notebooks/13_revision_Z_summary.py once d_metrics_long.csv exists.
"""
import pandas as pd

DS = ["Shanghai", "NHANES"]
OTHER = {"Shanghai": "NHANES", "NHANES": "Shanghai"}
MODELS = ["lr", "rf", "xgb", "tabpfn"]
FEAT = {"t1": {"f1": "f1", "f2": "f2"}, "t2": {"f1": "f1", "f2": "f2"}}
SETS = [("primary", ["f1", "f2"]), ("S1 no drift labs", ["f2_nodrift"]), ("S2 all 17", ["f1_all17", "f2_all17"]),
        ("S3 no waist", ["f1_nowaist", "f2_nowaist"])]
pfmt = lambda x: "< 0.001" if x < 0.001 else f"{x:.3f}"
NFEAT = {"f1": 9, "f2": 39, "f2_nodrift": 35, "f1_all17": 17, "f2_all17": 47, "f1_nowaist": 8, "f2_nowaist": 38}


def _load(OUT):
    d = OUT / "D_cross_dataset"
    return pd.read_csv(d / "d_metrics_long.csv"), pd.read_csv(d / "d_drop_external_minus_internal.csv")


def _get(long, te, st, t, m, direction, metric):
    r = long[(long["test"] == te) & (long["setting"] == st) & (long["task"] == t) & (long["model"] == m)
             & (long["direction"] == direction) & (long["metric"] == metric)]
    return None if r.empty else r.iloc[0]


def _dget(drop, te, st, t, m, metric):
    r = drop[(drop["test"] == te) & (drop["setting"] == st) & (drop["task"] == t) & (drop["model"] == m)
             & (drop["metric"] == metric)]
    return None if r.empty else r.iloc[0]


def section(OUT, table, ci, f3, sg, NAMES):
    long, drop = _load(OUT)
    cell = lambda r: "" if r is None else ci(r.estimate, r.ci_low, r.ci_high)
    dcell = lambda r: "" if r is None else ci(r["diff"], r.ci_low, r.ci_high, True)

    # table 1: primary AUROC, internal / external / drop, per test set
    rows = []
    for te in DS:
        for t in ["t1", "t2"]:
            for st in ["f1", "f2"]:
                for m in MODELS:
                    dr = _dget(drop, te, st, t, m, "auroc")
                    rows.append({"test set": te, "task": t, "features": f"{st} ({NFEAT[st]})", "model": NAMES[m],
                                 f"internal (trained on test set's dataset)": cell(_get(long, te, st, t, m, "internal", "auroc")),
                                 "external (trained on the other dataset)": cell(_get(long, te, st, t, m, "external", "auroc")),
                                 "external - internal (95% CI)": dcell(dr),
                                 "p_holm": "" if dr is None else pfmt(dr.p_holm)})
            if t == "t2":
                c = _get(long, te, "cdrs", "t2", "cdrs", "reference", "auroc")
                rows.append({"test set": te, "task": "t2", "features": "published inputs", "model": "CDRS",
                             f"internal (trained on test set's dataset)": "", "external (trained on the other dataset)": "",
                             "external - internal (95% CI)": f"AUROC {cell(c)}", "p_holm": ""})
    t1 = pd.DataFrame(rows)

    # table 2: primary f2, other metrics on the same test set
    mets = {"t1": [("DM AUPRC", "auprc_dm"), ("Brier", "brier"), ("macro F1", "f1_macro"),
                   ("DM cal. slope", "cal_slope_dm"), ("DM cal. intercept", "cal_intercept_dm")],
            "t2": [("AUPRC", "auprc"), ("Brier", "brier"), ("macro F1", "f1_macro"),
                   ("cal. slope", "cal_slope_dm"), ("cal. intercept", "cal_intercept_dm")]}
    rows2 = []
    for te in DS:
        for t in ["t1", "t2"]:
            for m in MODELS:
                for direction in ["internal", "external"]:
                    r = {"test set": te, "task": t, "model": NAMES[m], "trained on": te if direction == "internal" else OTHER[te]}
                    for lab, met in mets[t]:
                        r[lab if t == "t1" else lab] = cell(_get(long, te, "f2", t, m, direction, met))
                    rows2.append(r)
    t2a = pd.DataFrame([r for r in rows2 if r["task"] == "t1"]).drop(columns="task")
    t2b = pd.DataFrame([r for r in rows2 if r["task"] == "t2"]).drop(columns="task")

    # table 3: macro AUROC drop for every setting, side by side
    rows3 = []
    for te in DS:
        for t in ["t1", "t2"]:
            for lab, sts in SETS:
                for st in sts:
                    r = {"test set": te, "task": t, "analysis set": lab, "features": f"{st} ({NFEAT[st]})"}
                    for m in MODELS:
                        dr = _dget(drop, te, st, t, m, "auroc")
                        r[NAMES[m]] = "" if dr is None else sg(dr["diff"]) + ("*" if dr.p_holm < 0.05 else "")
                    rows3.append(r)
    t3 = pd.DataFrame(rows3)

    # numbers for the text
    pa = drop[drop["setting"].isin(["f1", "f2"]) & (drop["metric"] == "auroc")]
    n_sig = int((pa["p_holm"] < 0.05).sum())
    n_neg_sig = int(((pa["p_holm"] < 0.05) & (pa["diff"] < 0)).sum())
    n_pos_sig = int(((pa["p_holm"] < 0.05) & (pa["diff"] > 0)).sum())
    by = pa.groupby("test")["diff"].agg(["min", "max"])
    ext = long[(long["direction"] == "external") & long["setting"].isin(["f1", "f2"]) & (long["metric"] == "auroc")]
    best = ext.loc[ext.groupby(["test", "setting", "task"])["estimate"].idxmax()]
    nb = best["model"].value_counts()
    best_txt = ", ".join(f"{NAMES[m]} {int(nb.get(m, 0))}" for m in MODELS)
    small = pa.loc[pa.groupby(["test", "setting", "task"])["diff"].idxmax()]["model"].value_counts()
    small_txt = ", ".join(f"{NAMES[m]} {int(small.get(m, 0))}" for m in MODELS)
    cd = {te: _get(long, te, "cdrs", "t2", "cdrs", "reference", "auroc").estimate for te in DS}
    ext_t2 = ext[ext["task"] == "t2"].copy()
    ext_t2["cdrs"] = ext_t2["test"].map(cd)
    n_above = int((ext_t2["estimate"] > ext_t2["cdrs"]).sum())
    sens = drop[~drop["setting"].isin(["f1", "f2"]) & (drop["metric"] == "auroc")]
    n_sens_sig = int((sens["p_holm"] < 0.05).sum())

    d = OUT / "D_cross_dataset"
    sz = pd.read_csv(d / "d2_sample_sizes.csv").set_index(["dataset", "split"])
    lr_tab = pd.read_csv(d / "d2_lr_minus_tabpfn_external.csv")
    lt = pd.DataFrame({"test set": lr_tab["test"], "trained on": lr_tab["trained_on"],
                       "features": lr_tab["setting"].map(lambda x: f"{x} ({NFEAT[x]})"), "task": lr_tab["task"],
                       "LR - TabPFN AUROC (95% CI)": [ci(r["diff"], r.ci_low, r.ci_high, True) for _, r in lr_tab.iterrows()],
                       "p": lr_tab["p"].map(pfmt), "p_holm": lr_tab["p_holm"].map(pfmt)})
    sup = lr_tab[lr_tab["supports_lr_transfers_better"]]
    n_lt = len(sup)
    lt_cells = "; ".join(f"{r.test} test set, {r.setting} {r.task}" for r in sup.itertuples()) or "none"
    cdr = pd.read_csv(d / "d2_minus_cdrs.csv")
    ct = pd.DataFrame({"test set": cdr["test"], "trained on": cdr["trained_on"], "direction": cdr["direction"],
                       "features": cdr["setting"].map(lambda x: f"{x} ({NFEAT[x]})"), "model": cdr["model"].map(NAMES),
                       "model - CDRS AUROC, DeLong (95% CI)": [ci(r["diff"], r.ci_low, r.ci_high, True)
                                                               for _, r in cdr.iterrows()],
                       "p_holm, DeLong": cdr["p_holm"].map(pfmt),
                       "bootstrap 95% CI": [f"{sg(r.boot_ci_low)} to {sg(r.boot_ci_high)}" for _, r in cdr.iterrows()],
                       "p_holm, bootstrap": cdr["boot_p_holm"].map(pfmt)})
    ci_ = cdr["direction"] == "internal"

    def cdrs_counts(col):
        sig = cdr[col] < 0.05
        return (int((sig & ci_ & (cdr["diff"] > 0)).sum()), int((sig & ci_ & (cdr["diff"] < 0)).sum()),
                int((sig & ~ci_ & (cdr["diff"] > 0)).sum()), int((sig & ~ci_ & (cdr["diff"] < 0)).sum()))
    c_int_hi, _, c_ext_hi, c_ext_lo = cdrs_counts("p_holm")
    boot_same = cdrs_counts("boot_p_holm") == cdrs_counts("p_holm")
    c_int_n, c_ext_n = int(ci_.sum()), int((~ci_).sum())
    lo = cdr[(cdr["p_holm"] < 0.05) & ~ci_ & (cdr["diff"] < 0)]
    lo_txt = ", ".join(NAMES[m] for m in lo["model"]) + (
        f" ({'/'.join(sorted(set(lo['setting'])))}, trained on {'/'.join(sorted(set(lo['trained_on'])))}, tested on "
        f"{'/'.join(sorted(set(lo['test'])))})" if len(lo) else "")
    hi_int = cdr[(cdr["p_holm"] < 0.05) & ci_ & (cdr["diff"] > 0)]
    hi_set = "/".join(sorted(set(hi_int["setting"])))
    chk = pd.read_csv(d / "d2_independent_check.csv")
    chk_t = pd.DataFrame({"quantity": chk["quantity"], "recomputed (sklearn)": chk["recomputed_sklearn"].map(lambda x: f"{x:.6f}"),
                          "reported": chk["reported"].map(lambda x: f"{x:.6f}"), "reported in": chk["reported_in"]})

    return f"""## D. Cross-dataset evaluation (post hoc)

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

{table(t1)}

**Primary f2, other metrics, t1** (same test set compared only; calibration of the raw probabilities, one vs rest):

{table(t2a)}

**Primary f2, other metrics, t2:**

{table(t2b)}

**AUROC drop (external - internal) in every analysis set** (* Holm-adjusted p < 0.05; full CIs in
`d_drop_external_minus_internal.csv`, `d_drop_auroc_table.csv`):

{table(t3)}

In the primary set, {n_sig} of {len(pa)} AUROC differences between the externally and the internally trained model
have a Holm-adjusted p < 0.05 ({n_neg_sig} lower, {n_pos_sig} higher for the external model). The differences range
from {sg(by.loc['NHANES', 'min'])} to {sg(by.loc['NHANES', 'max'])} on the NHANES test set and from
{sg(by.loc['Shanghai', 'min'])} to {sg(by.loc['Shanghai', 'max'])} on the Shanghai test set. In S1 to S3,
{n_sens_sig} of {len(sens)} AUROC differences have a Holm-adjusted p < 0.05. A drop without a significant difference
is not evidence of equivalence: the Shanghai test set has {sz.loc[('Shanghai', 'test'), 'dm']} DM cases (of
{sz.loc[('Shanghai', 'test'), 'n']:,}), so its CIs are wide, and the training sets differ in size (Shanghai dev
{sz.loc[('Shanghai', 'dev (training)'), 'n']:,} people with {sz.loc[('Shanghai', 'dev (training)'), 'dm']} DM, NHANES dev
{sz.loc[('NHANES', 'dev (training)'), 'n']:,} with {sz.loc[('NHANES', 'dev (training)'), 'dm']} DM; `d2_sample_sizes.csv`).

**Ranking of the external models** (point estimates, not a test): across the {len(best)} primary test set / feature
set / task cells, the highest external AUROC belongs to: {best_txt}; the smallest drop to: {small_txt}.

**LR - TabPFN, external models, primary set** (paired bootstrap of AUROC on the same people, 1,000 resamples, Holm
over the 8 cells; `d2_lr_minus_tabpfn_external.csv`):

{table(lt)}

LR transfers better than TabPFN in {n_lt} of {len(lr_tab)} cells ({lt_cells}). In the other cells the difference is
not shown after Holm adjustment, so LR ranks above TabPFN on the point estimate only.

**Model - CDRS on the same test set, t2** (DeLong test of AUROC on the same people, primary; paired bootstrap with
{int(cdr['boot_n_used'].min()):,} resamples as a check; Holm over all {len(cdr)} comparisons for each;
`d2_minus_cdrs.csv`). The earlier version used a 1,000-resample bootstrap, whose smallest p (1/1001) is too coarse for
Holm over {len(cdr)} tests:

{table(ct)}

Internally trained models have a higher AUROC than CDRS (DeLong, Holm-adjusted p < 0.05) in {c_int_hi} of {c_int_n}
comparisons (all {hi_set}). Externally trained models: higher in {c_ext_hi} and lower in {c_ext_lo} of {c_ext_n}
comparisons (lower: {lo_txt}); for the rest no difference from CDRS is shown after Holm adjustment, which does not show
equivalence. The bootstrap check gives {'the same' if boot_same else 'different'} counts.

**Independent check** (recomputed with scikit-learn directly from the saved probabilities, without
`src/evaluation.py`; `d2_independent_check.csv`): the largest absolute difference from the reported value is
{chk['abs_difference'].max():.1e}.

{table(chk_t)}
"""


def claims(OUT, f3, sg):
    long, drop = _load(OUT)
    pa = drop[drop["setting"].isin(["f1", "f2"]) & (drop["metric"] == "auroc")]
    n_neg_sig = int(((pa["p_holm"] < 0.05) & (pa["diff"] < 0)).sum())
    ext = long[(long["direction"] == "external") & long["setting"].isin(["f1", "f2"]) & (long["metric"] == "auroc")]
    best = ext.loc[ext.groupby(["test", "setting", "task"])["estimate"].idxmax()]
    n_tab = int((best["model"] == "tabpfn").sum())
    n_lr = int((best["model"] == "lr").sum())
    lr_tab = pd.read_csv(OUT / "D_cross_dataset" / "d2_lr_minus_tabpfn_external.csv")
    sup = lr_tab[lr_tab["supports_lr_transfers_better"]]
    n_lt = len(sup)
    lt_cells = "; ".join(f"{r.test} test set, {r.setting} {r.task}" for r in sup.itertuples()) or "none"
    return f"""11. **Generalisation across datasets (new, D).** Any statement that the models transfer between the two datasets
    must cite the primary cross-dataset result: {n_neg_sig} of {len(pa)} external models have a significantly lower AUROC
    than the internal model on the same test set (Holm-adjusted p < 0.05), with the shared, harmonised features only.
    The analysis is post hoc, uses fewer features than the main models, and the waist measurement site differs.
    Any statement that TabPFN is the best model should be limited to internal evaluation. Trained on the other
    dataset, TabPFN has the highest point AUROC in {n_tab} of {len(best)} primary cells and LR in {n_lr}; "LR transfers
    better than TabPFN" is supported by the paired test only in {n_lt} of {len(lr_tab)} cells ({lt_cells}), and is a
    ranking elsewhere. Non-significant drops must not be described as equivalent performance.
"""
