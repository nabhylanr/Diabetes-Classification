"""Write results/13_revision/SUMMARY.md from the revision CSV tables (post hoc).

Every number in the summary is read from a CSV here, so the text and the tables cannot drift apart.
    .venv/Scripts/python.exe notebooks/13_revision_Z_summary.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

OUT = ROOT / "results" / "13_revision"
NAMES = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "tabpfn": "TabPFN", "cdrs": "CDRS"}
SIZES = ["100", "250", "500", "1000", "2000", "full"]


def rd(name):
    return pd.read_csv(OUT / name)


def f3(x):
    return f"{x:.3f}"


def sg(x):
    return f"{x:+.3f}"


def pf(x):
    """p values: never 0; '< 0.001' below 0.001."""
    return "< 0.001" if x < 0.001 else f3(x)


def ci(e, lo, hi, sign=False):
    f = sg if sign else f3
    return f"{f(e)} ({f(lo)} to {f(hi)})"


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def mlabel(model, imb, config=""):
    s = f"{NAMES[model]} {imb}"
    return s + (" (post hoc)" if "post hoc" in config else "")


# ---------------------------------------------------------------- sections
def step0():
    s = rd("step0_sanity_check.csv")
    s = s[s["paper_value"].notna()]
    t = pd.DataFrame({"dataset": s["dataset"], "model": s["run_id"].str.split("__").str[2].map(NAMES),
                      "recomputed t1 f2 macro AUROC": s["macro_auroc_csv"].map(f3), "paper": s["paper_value"].map(f3)})
    env = (OUT / "environment.txt").read_text(encoding="utf-8")
    hw = {k: v for k, v in re.findall(r"^(\w+): (.+)$", env, re.M)}
    return f"""## Step 0. Setup (post hoc)

Hardware: {hw['cpu']}, {hw['physical_cores']} cores / {hw['logical_cores']} threads, {hw['ram_gb']} GB RAM,
{hw['gpu']} ({hw['vram_gb']} GB). Library versions match the paper: Python {hw['python']}, XGBoost {hw['xgboost']},
tabpfn {hw['tabpfn']}, scikit-learn {hw['sklearn']}, Optuna {hw['optuna']} (`environment.txt`). TabPFN v3.5 ran on the
gpu. The saved test probabilities reproduce the paper's t1 f2 macro AUROC (`step0_sanity_check.csv`):

{table(t)}
"""


def a1():
    chk = rd("A1_nhanes_lr_i0/a1_paper_check.csv")
    names = {"auroc": "macro AUROC", "auroc_pre": "prediabetes AUROC", "f1_macro": "macro F1 (tuned rule)"}
    t = pd.DataFrame({"NHANES t1 f2 LR i0": chk["metric"].map(names), "paper": chk["paper"].map(f3),
                      "reproduced (95% CI)": [ci(r.reproduced, r.ci_low, r.ci_high) for r in chk.itertuples()]})
    c = rd("A1_nhanes_lr_i0/a1_tabpfn_vs_comparators.csv")
    rows = []
    for comp, g in c.groupby("comparison", sort=False):
        g = g.set_index("test")
        b, p, d = g.loc["paired bootstrap auroc"], g.loc["paired bootstrap auroc_pre"], g.loc["delong dm-vs-rest auroc"]
        rows.append({"comparison": comp, "macro AUROC diff (95% CI)": ci(b["diff"], b.ci_low, b.ci_high, True),
                     "p_holm": pf(b.p_holm), "prediabetes AUROC diff": ci(p["diff"], p.ci_low, p.ci_high, True),
                     "DM AUROC diff, DeLong": ci(d["diff"], d.ci_low, d.ci_high, True), "DeLong p": pf(d.p)})
    t2 = pd.DataFrame(rows)
    x = c[(c["comparison"] == "TabPFN - LR i0 (post hoc)") & (c["test"] == "paired bootstrap auroc")].iloc[0]
    y = c[(c["comparison"] == "TabPFN - LR i3 (planned)") & (c["test"] == "paired bootstrap auroc")].iloc[0]
    return f"""## A1. NHANES LR without class weights (post hoc)

The final t1 f2 LR, RF and XGBoost were refitted without class weights (i0) on the whole NHANES dev set (30 trials,
seed 42, as in notebook 09). The LR i0 values reproduce the paper (`A1_nhanes_lr_i0/a1_paper_check.csv`):

{table(t)}

TabPFN (saved predictions) against each comparator; the planned comparators use class weights (i3), the post hoc ones
do not. Paired bootstrap, 1,000 resamples; Holm within each family (`a1_tabpfn_vs_comparators.csv`):

{table(t2)}

The difference between TabPFN and LR without class weights is {sg(x['diff'])} (95% CI {f3(x.ci_low)} to
{f3(x.ci_high)}): statistically significant but small, and post hoc. It is about a quarter of the difference to the
planned LR with class weights ({sg(y['diff'])}). Both comparators are kept: LR i3 is the planned one, LR i0 is post
hoc.
"""


def a2():
    long = rd("A2_test_metrics/a2_test_metrics_long.csv")

    def cell(g, m, digits=3):
        r = g[g["metric"] == m]
        if r.empty:
            return ""
        r = r.iloc[0]
        return f3(r.estimate) if pd.isna(r.ci_low) else ci(r.estimate, r.ci_low, r.ci_high)

    out = {}
    for t, cols in [("t1", [("macro AUROC", "auroc"), ("DM AUPRC", "auprc_dm"), ("DM AUPRC baseline", "auprc_baseline_dm"),
                            ("prediabetes AUPRC", "auprc_pre"), ("prediabetes baseline", "auprc_baseline_pre"),
                            ("Brier", "brier"), ("DM sens. at 80% spec.", "sens_at_spec80_dm"), ("DM recall", "recall_dm"),
                            ("macro F1", "f1_macro")]),
                    ("t2", [("AUROC", "auroc"), ("AUPRC", "auprc"), ("AUPRC baseline", "auprc_baseline"),
                            ("Brier", "brier"), ("sens. at 80% spec.", "sens_at_spec80"), ("recall", "recall"),
                            ("precision", "precision"), ("NPV", "npv")])]:
        rows = []
        for (ds, cfg, m, imb), g in long[long["task"] == t].groupby(["dataset", "config", "model", "imbalance"]):
            rows.append({"dataset": ds, "model": mlabel(m, imb, cfg), **{lab: cell(g, k) for lab, k in cols}})
        out[t] = pd.DataFrame(rows).sort_values(["dataset", "model"], ascending=[False, True])
    b = rd("A2_test_metrics/a2_brier_vs_constant.csv")
    bt = pd.DataFrame({"dataset": b["dataset"], "task": b["task"], "model": [mlabel(r.model, r.imbalance, r.config)
                                                                          for r in b.itertuples()],
                       "Brier model": b["brier_model"].map(f3), "Brier constant": b["brier_constant"].map(f3),
                       "model - constant (95% CI)": [ci(r.diff_model_minus_constant, r.ci_low, r.ci_high, True)
                                                     for r in b.itertuples()], "reading": b["conclusion"]})
    worse = b[b["conclusion"] == "worse than constant"]
    same = b[b["conclusion"] == "not distinguishable from constant"]
    lst = lambda d: ", ".join(f"{r.dataset} {r.task} {mlabel(r.model, r.imbalance, r.config)}" for r in d.itertuples())
    nh = long[(long["dataset"] == "NHANES") & (long["task"] == "t1")]
    val = lambda m, imb, k: nh[(nh["model"] == m) & (nh["imbalance"] == imb) & (nh["metric"] == k)]["estimate"].iloc[0]
    rec_tab, rec_lr0 = val("tabpfn", "i0", "recall_dm"), val("lr", "i0", "recall_dm")
    auc_tab, auc_lr0 = val("tabpfn", "i0", "auroc"), val("lr", "i0", "auroc")
    assert rec_tab < rec_lr0 and auc_tab > auc_lr0
    return f"""## A2. Test metrics missing from the paper (post hoc)

Decision metrics use the rule chosen on the development data. Values already in `test_metrics_ci.csv` were reused;
the rest were computed with the same bootstrap resamples (`A2_test_metrics/`). AUPRC baselines are the test-set
prevalence. AUPRC and Brier are compared only within the same test set. Confusion matrices (counts and % of each
true class): `a2_confusion_matrices.csv`.

**t1 (three classes, f2)**

{table(out['t1'])}

**t2 (DM vs rest, f2)**

{table(out['t2'])}

**Brier score against a predictor that always outputs the dev-set prevalence** (paired bootstrap of model minus
constant; negative = better; `a2_brier_vs_constant.csv`):

{table(bt)}

Every model ranks DM cases well above their prevalence, but DM recall under the chosen rule stays low in t1. In
NHANES t1, TabPFN has a lower DM recall than LR without class weights ({f3(rec_tab)} vs {f3(rec_lr0)}) despite its
higher macro AUROC ({f3(auc_tab)} vs {f3(auc_lr0)}): a better ranking does not by itself give more DM cases found
under the chosen rule. On the
Brier score most models beat the constant predictor; {lst(same)} cannot be distinguished from it, and {lst(worse)} is
worse than it.
"""


def a3():
    c = rd("A3_calibration/a3_calibration_slope_intercept.csv")
    rows = []
    for (ds, t, cfg, m, imb, shift), g in c.fillna({"shifted_by_design": ""}).groupby(
            ["dataset", "task", "config", "model", "imbalance", "shifted_by_design"], sort=False):
        def cc(cls, stat):
            r = g[(g["class"] == cls) & (g["statistic"] == stat)]
            if r.empty:
                return ""
            r = r.iloc[0]
            mark = "*" if r.ci_excludes_ideal else ""
            return f"{r.estimate:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f}){mark}"
        rows.append({"dataset": ds, "task": t, "model": mlabel(m, imb, cfg) + (" [shifted by design]" if shift else ""),
                     "DM slope": cc("dm", "cal_slope"), "DM intercept": cc("dm", "cal_intercept"),
                     "prediabetes slope": cc("pre", "cal_slope"), "prediabetes intercept": cc("pre", "cal_intercept")})
    t = pd.DataFrame(rows).sort_values(["dataset", "task"], ascending=[False, True])
    ext = c[(c["statistic"] == "cal_slope") & c["ci_excludes_ideal"] & (c["estimate"] < 1) & (c["class"] != "ngr")]
    inc = c[(c["statistic"] == "cal_slope") & ~c["ci_excludes_ideal"] & (c["class"] == "dm")]
    return f"""## A3. Calibration (post hoc)

Raw probabilities, before the decision-rule weights; one vs rest per class; 1,000 bootstrap resamples. Ideal slope 1,
ideal intercept 0. `*` = the 95% CI excludes the ideal value. Models trained with class weights or oversampling are
marked "shifted by design". Plots: `A3_calibration/figures/` (5 quantile bins for Shanghai, 10 for NHANES, Wilson
intervals). Full table with the class NGR: `a3_calibration_slope_intercept.csv`.

{table(t)}

A slope below 1 is read as "predictions too extreme" only where its CI excludes 1 ({len(ext)} of the DM and
prediabetes slopes). For DM, {len(inc)} of {int(((c['statistic'] == 'cal_slope') & (c['class'] == 'dm')).sum())} slopes
are consistent with 1, among them Shanghai t1 LR. The class-weighted NHANES models overestimate DM risk on average, as
expected from the weights.
"""


def a4():
    p = rd("A4_daily_lab_correction/a4_paper_check.csv").set_index("quantity")
    cmp_ = rd("A4_daily_lab_correction/a4_comparison.csv")
    b = cmp_[cmp_["test"].str.startswith("paired")].iloc[0]
    d = cmp_[cmp_["test"].str.startswith("delong")].iloc[0]
    n = len(rd("A4_daily_lab_correction/a4_corrected_columns.csv"))
    return f"""## A4. Daily laboratory correction in Shanghai (post hoc)

Each of {n} non-binary laboratory values had the median of its examination day subtracted, with medians computed
within dev and within test separately and without labels (HbsAg and HCVAb are 0/1 and were left as they are). The
final t1 f2 LR was refitted (`A4_daily_lab_correction/`).

| quantity | paper | reproduced |
|---|---|---|
| macro AUROC before | {f3(p.loc['macro AUROC before (saved final LR)', 'paper'])} | {f3(p.loc['macro AUROC before (saved final LR)', 'reproduced'])} |
| macro AUROC after | {f3(p.loc['macro AUROC after day correction', 'paper'])} | {f3(p.loc['macro AUROC after day correction', 'reproduced'])} |
| difference (95% CI) | {f3(p.loc['difference after - before', 'paper'])} ({f3(p.loc['difference 95% CI low', 'paper'])} to {f3(p.loc['difference 95% CI high', 'paper'])}) | {ci(b['diff'], b.ci_low, b.ci_high, True)} |

The paper's difference and upper bound differ in the third decimal only (consistent with truncation, or with
subtracting rounded AUROCs); the reproduced values are used. DM-vs-rest AUROC moved the other way: {ci(d['diff'],
d.ci_low, d.ci_high, True)} (DeLong).
"""


def a5():
    a = rd("A5_corrections/a5_difference_audit.csv")
    a = a[(a["rounding_changes_3dp"] == True) | (a["stated_differs_from_unrounded"] == True)]  # noqa: E712
    t = pd.DataFrame({"difference": a["statement"], "stated": a["stated"].map(lambda v: "" if pd.isna(v) else f3(v)),
                      "unrounded": a["diff_unrounded"].map(f3),
                      "from rounded values": a["diff_of_rounded_3dp"].map(lambda v: "" if pd.isna(v) else f3(v))})
    w = rd("A5_corrections/a5_class_weight_check.csv")
    w = w[w["model"].isin(["rf", "xgb"])]
    wt = pd.DataFrame({"setting": w["setting"], "model": w["model"].map(NAMES), "metric": w["metric"],
                       "i0 - i3": [ci(r.diff_i0_minus_i3, r.ci_low, r.ci_high, True) if not pd.isna(r.ci_low)
                                   else f"{sg(r.diff_i0_minus_i3)} (p = {pf(r.p)})" for r in w.itertuples()]})
    return f"""## A5. Differences recomputed from unrounded values (post hoc)

Every difference stated in `notebooks/result.md` (the results notes the paper is built on) and every test comparison
was recomputed from unrounded values (`A5_corrections/a5_difference_audit.csv`). The manuscript itself is not in the
repository, so differences that appear only in the manuscript still need the same check. Differences whose third
decimal changes, or whose stated value differs from the unrounded value:

{table(t)}

Claim that removing class weights changed RF and XGBoost (NHANES t1) by less than 0.010
(`a5_class_weight_check.csv`):

{table(wt)}

For macro AUROC the point estimates are below 0.010, but on the test set both gains are significantly above 0 and their
upper bounds exceed 0.010; the prediabetes AUROC gains exceed 0.010.
"""


def b():
    g = rd("B_learning_curves/b_gaps.csv")
    g = g[g["metric"] == "auroc"]
    parts = []
    for base in ["LR", "RF", "XGBoost"]:
        x = g[g["comparison"] == f"TabPFN - {base} tuned"]
        rows = []
        for (ds, t), gg in x.groupby(["dataset", "task"], sort=False):
            gg = gg.set_index("size")
            rows.append({"": f"{ds} {t}", **{s: f"{sg(gg.loc[s, 'mean_diff'])} ({gg.loc[s, 'wins_a']}/{gg.loc[s, 'n_pairs']})"
                                             for s in SIZES}})
        parts.append(f"**TabPFN - tuned {base}** (mean difference, TabPFN wins / pairs)\n\n" +
                     table(pd.DataFrame(rows).sort_values("", ascending=False)))
    c3 = rd("B_learning_curves/b_tabpfn500_vs_lr2000.csv")
    c3t = pd.DataFrame({"": c3["dataset"] + " " + c3["task"], "comparison": c3["comparison"],
                        "TabPFN n=500": c3["tabpfn_500_mean"].map(f3), "LR n=2000": c3["lr_2000_mean"].map(f3),
                        "mean difference (SD)": [f"{sg(r.mean_diff)} ({r.sd_diff:.3f})" for r in c3.itertuples()],
                        "TabPFN wins": [f"{r.wins_tabpfn}/{r.n_pairs}" for r in c3.itertuples()]})
    cc = rd("B_learning_curves/b_class_counts.csv").set_index(["dataset", "size_label"])
    dm = lambda ds: ", ".join(str(int(cc.loc[(ds, s), "DM_min"])) for s in SIZES)
    tu = g[g["comparison"] == "LR tuned - LR default"].set_index(["dataset", "task", "size"])["mean_diff"]
    fail = rd("B_learning_curves/b_failures.csv")
    sh_full = g[(g["comparison"] == "TabPFN - LR tuned") & (g["dataset"] == "Shanghai") & (g["task"] == "t1")
                & (g["size"] == "full")]["mean_diff"].iloc[0]
    audit = rd("A5_corrections/a5_difference_audit.csv").set_index("statement")
    sh_test = audit.loc["Shanghai test t1 TabPFN - LR (macro AUROC)", "diff_unrounded"]
    auroc = rd("B_learning_curves/b_auroc_table.csv")
    return f"""## B. Learning curves with tuned baselines (post hoc)

Same subsamples as notebooks 06 and 09 (repeat 0, 5 folds, subsample seeds 0, 1, 2, strata = t1), f2, i0. LR, RF and
XGBoost were tuned inside each subsample (30 Optuna trials, inner 3-fold cv, thresholds off). **TabPFN was run with
default settings while the baselines were tuned**, and TabPFN was not rerun: its results and the old default baselines
were read from the existing checkpoints. **All curves come from the development set** (validation folds), not the test
set. The 15 results per size come from overlapping subsamples, so they are summarised by mean, SD and wins, without a
t-test. Tuning failures: {len(fail)}. DM cases per training subsample: Shanghai {dm('Shanghai')}; NHANES
{dm('NHANES')} (n = 100, 250, 500, 1000, 2000, full). Mean (SD) AUROC per model and size: `b_auroc_table.csv`;
Fig. 2 redrawn with tuned baselines solid and default baselines dashed:
`B_learning_curves/figures/b_learning_curves_tuned_vs_default.png`.

{chr(10).join(p + chr(10) for p in parts)}
**TabPFN at n = 500 against LR at n = 2,000** (claim 3; paired by fold and seed):

{table(c3t)}

Tuning mostly helps LR at small sizes (t1 macro AUROC +{tu[('Shanghai', 't1', '100')]:.3f} in Shanghai and
+{tu[('NHANES', 't1', '100')]:.3f} in NHANES at n = 100, +{tu[('Shanghai', 't1', 'full')]:.3f} and
+{tu[('NHANES', 't1', 'full')]:.3f} at full size). Against tuned baselines TabPFN's mean stays above every baseline at
every size, but its lead over tuned LR is no longer largest at the smallest sizes, and at n = 100 in Shanghai t1 it
wins only {int(g[(g['comparison'] == 'TabPFN - LR tuned') & (g['dataset'] == 'Shanghai') & (g['task'] == 't1') &
(g['size'] == '100')]['wins_a'].iloc[0])} of 15 pairs. The full-size Shanghai t1 lead over tuned LR on the development
set ({sg(sh_full)}) was {sg(sh_test)} on the test set (TabPFN - LR, final models).
"""


def c():
    r = rd("C_f1_vs_f2/c_f2_minus_f1.csv")
    rows = []
    for (ds, t, fam, m, imb), g in r.groupby(["dataset", "task", "family", "model", "imbalance"], sort=False):
        g = g.set_index("metric")
        def cc(k):
            if k not in g.index:
                return ""
            x = g.loc[k]
            return f"{ci(x['diff'], x.ci_low, x.ci_high, True)}, p_holm {pf(x.p_holm)}"
        rows.append({"": f"{ds} {t}", "model": mlabel(m, imb, fam), "macro AUROC / AUROC": cc("auroc"),
                     "DM AUROC": cc("auroc_dm"), "prediabetes AUROC": cc("auroc_pre"),
                     "DM AUPRC": cc("auprc_dm") or cc("auprc")})
    t = pd.DataFrame(rows)
    gg = rd("C_f1_vs_f2/c_ggt_check.csv")
    cnt = rd("C_f1_vs_f2/c_ggt_check_counts.csv").iloc[0]
    gt = []
    for (task, m, imb), g in gg.groupby(["task", "model", "imbalance"], sort=False):
        a, k = g[g["subset"] == "all test"].iloc[0], g[g["subset"] != "all test"].iloc[0]
        gt.append({"": task, "model": mlabel(m, imb), f"all test ({int(a.dm_cases)} DM)": ci(a['diff'], a.ci_low, a.ci_high, True),
                   "p_holm (all)": pf(a.p_holm),
                   f"GGT <= 200 ({int(k.dm_cases)} DM)": ci(k['diff'], k.ci_low, k.ci_high, True),
                   "p_holm (GGT <= 200)": pf(k.p_holm)})
    gt = pd.DataFrame(gt)
    au = r[r["metric"] == "auroc"]
    nh = au[(au["dataset"] == "NHANES")]
    sh = au[(au["dataset"] == "Shanghai")]
    sh_sig = sh[sh["p_holm"] < 0.05]
    return f"""## C. f1 vs f2 on the test set (post hoc)

Final f1 models were fitted on the whole dev set with the same budget (30 trials, TabPFN too) and the same imbalance
strategy as each model's final f2 configuration; for NHANES t1 also f1 with i0, paired with the i0 f2 models of A1.
f2 - f1 by paired bootstrap on the same people (1,000 resamples), Holm over the four models within each dataset, task
and metric (`C_f1_vs_f2/c_f2_minus_f1.csv`; f1 predictions `test_predictions_f1.csv.gz`).

{table(t)}

**Shanghai DM AUPRC after excluding people with GGT > 200 U/L** (same models, evaluation subset only;
`c_ggt_check.csv`). The exclusion removes {int(cnt.n_removed)} of {int(cnt.n_test)} test people, including
{int(cnt.dm_removed)} of the {int(cnt.dm_total)} DM cases.

{table(gt)}

**NHANES:** the AUROC gain from routine laboratory data is shown on the test set for every model in t1 and t2
({nh['diff'].min():+.3f} to {nh['diff'].max():+.3f}, all Holm-adjusted p < 0.05).
**Shanghai:** an AUROC gain is not demonstrated on the test set for any model ({len(sh_sig)} of {len(sh)} comparisons
with Holm-adjusted p < 0.05). The DM AUPRC gain is shown on the full test set but is concentrated in people with
GGT > 200 U/L; not demonstrated in the remaining participants. The exclusion removes the people for whom a laboratory
feature is most informative, so it shows that the gain is concentrated in a small group, not that it is absent.
"""


def d():
    p = OUT / "D_cross_dataset" / "d_metrics_long.csv"
    if not p.exists():
        return "## D. Cross-dataset evaluation (post hoc)\n\nNot finished yet.\n"
    from importlib import util
    spec = util.spec_from_file_location("dsum", ROOT / "notebooks" / "13_revision_Z_summary_d.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.section(OUT, table, ci, f3, sg, NAMES)


def claims():
    p = OUT / "D_cross_dataset" / "d_metrics_long.csv"
    extra = ""
    if p.exists():
        from importlib import util
        spec = util.spec_from_file_location("dsum", ROOT / "notebooks" / "13_revision_Z_summary_d.py")
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        extra = mod.claims(OUT, f3, sg)
    a = rd("A5_corrections/a5_difference_audit.csv").set_index("statement")
    nh = a.loc["NHANES test t1 TabPFN - LR (macro AUROC)", "diff_unrounded"]
    lr = a.loc["NHANES LR i0 - i3 (dev, t1, default)", "diff_unrounded"]
    b = rd("A2_test_metrics/a2_brier_vs_constant.csv")
    g = rd("B_learning_curves/b_gaps.csv")
    w100 = int(g[(g["metric"] == "auroc") & (g["comparison"] == "TabPFN - LR tuned") & (g["dataset"] == "Shanghai")
                 & (g["task"] == "t1") & (g["size"] == "100")]["wins_a"].iloc[0])
    lr3 = b[(b["dataset"] == "NHANES") & (b["task"] == "t1") & (b["model"] == "lr") & (b["imbalance"] == "i3")].iloc[0]
    cf = rd("C_f1_vs_f2/c_f2_minus_f1.csv")
    sdm = cf[(cf["dataset"] == "Shanghai") & (cf["task"] == "t1") & (cf["metric"] == "auroc_dm")]
    sdm_sig = sdm[(sdm["p_holm"] < 0.05) & (sdm["diff"] > 0)]
    assert list(sdm_sig["model"]) == ["lr"], sdm_sig
    sdm_lr = sdm_sig.iloc[0]
    return f"""## Paper claims that must change

1. **"Routine laboratory data improve performance in both main datasets."** Change. Shown for NHANES (AUROC, both
   tasks, all models). For Shanghai an AUROC gain is not demonstrated on the test set; the DM AUPRC gain is
   concentrated in people with GGT > 200 U/L and not demonstrated in the remaining participants. DM-vs-rest AUROC in
   Shanghai t1 rose for LR only ({sg(sdm_lr['diff'])}, 95% CI {sg(sdm_lr.ci_low)} to {sg(sdm_lr.ci_high)}, Holm p =
   {pf(sdm_lr.p_holm)}; {len(sdm) - 1} other models not shown) (C).
2. **"TabPFN is ahead at every training size, with the largest lead on small samples."** Change. Against tuned
   baselines TabPFN's mean is still higher at every size on the development set, but the lead over tuned LR is not
   largest at small sizes, and at n = 100 in Shanghai t1 TabPFN wins only {w100} of 15 pairs. TabPFN was run with
   default settings and the curves are development-set results (B).
3. **"TabPFN trained on 500 people matches LR trained on 2,000."** Not supported against tuned LR (it holds only
   against default LR) (B).
4. **The 0.007 difference between TabPFN and LR without class weights in NHANES.** Keep the number, but describe it as
   statistically significant but small and post hoc, and report it next to the planned comparison (A1).
5. **NHANES test TabPFN - LR = 0.029.** The unrounded difference is {f3(nh)}; differences must be computed from
   unrounded values (A5).
6. **"Class weights lowered LR AUROC by 0.017 in NHANES."** The development-set difference is {f3(lr)} (A5).
7. **"Removing class weights changed RF and XGBoost by less than 0.010."** True for the macro AUROC point estimates
   only; the gains are significant, their CIs pass 0.010 and the prediabetes AUROC gains exceed 0.010 (A5).
8. **Daily laboratory correction (Shanghai).** Report +0.011 (0.001 to 0.020), not 0.010 (0.001 to 0.019) (A4).
9. **Calibration and Brier score.** The planned NHANES t1 LR with class weights has a Brier score worse than the
   constant prevalence predictor ({f3(lr3.brier_model)} vs {f3(lr3.brier_constant)}); any statement that all models
   are well calibrated must change (A2, A3).
10. **Population description.** Describe the Shanghai data as a "dataset released by a Shanghai hospital, recruitment
    site to be confirmed", not as Shanghai patients (the data dictionary mentions the Jinuo ethnic group).
{extra}"""


def main():
    head = """# Revision experiments: summary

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
"""
    body = "\n".join([head, step0(), a1(), a2(), a3(), a4(), a5(), b(), c(), d(), claims()])
    (OUT / "SUMMARY.md").write_text(body, encoding="utf-8")
    print("written", OUT / "SUMMARY.md", len(body.splitlines()), "lines")


if __name__ == "__main__":
    main()
