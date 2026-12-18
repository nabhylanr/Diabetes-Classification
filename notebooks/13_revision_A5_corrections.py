"""Revision Part A, corrections after review (post hoc).

1. Brier score of every model minus the constant (dev-prevalence) predictor, paired bootstrap on the same people.
2. Calibration: flag whether the 95% ci of slope / intercept excludes the ideal value (1 / 0).
3. Audit of reported differences: unrounded difference vs difference of rounded values, for every difference stated
   in notebooks/result.md (the results notes the paper is built on) and every test comparison.
4. Check of the claim that removing class weights changed RF and XGBoost (NHANES t1) by less than 0.010.

    .venv/Scripts/python.exe notebooks/13_revision_A5_corrections.py
Needs the outputs of 13_revision_A_test_metrics.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, revision as R

import joblib
import numpy as np
import pandas as pd

RES = D.RESULTS
NH = RES / "09_nhanes"
OUT_A2 = R.out_dir("A2_test_metrics")
OUT_A3 = R.out_dir("A3_calibration")
OUT_A5 = R.out_dir("A5_corrections")
DATA = {ds: R.load(ds) for ds in R.DATASETS}
NEW_NH = {p.stem: joblib.load(p) for p in (R.CKPT / "nhanes" / "final").glob("t1__f2__*__i0__tuned.joblib")}


# ---------------------------------------------------------------- 1. brier vs constant predictor
def brier_vs_constant():
    rows = []
    for ds in R.DATASETS:
        dev, test, _, _ = DATA[ds]
        fits = {k: v for k, v in R.saved_final(ds).items() if k.split("__")[1] == "f2"}
        if ds == "NHANES":
            fits |= NEW_NH
        for rid, f in fits.items():
            t, _, m, imb, _ = rid.split("__")
            y, ydev, p = test[t].to_numpy(), dev[t].to_numpy(), f["proba"]
            prev = np.bincount(ydev, minlength=3) / len(ydev) if t == "t1" else ydev.mean()

            def fn(yy, pp, t=t, prev=prev):
                bm = E.ranking_metrics(t, yy, pp)["brier"]
                bc = R.brier_constant(t, yy, prev)
                return {"brier_model": bm, "brier_constant": bc, "diff": bm - bc}

            b = R.bootstrap(t, y, p, fn)
            d = b.loc["diff"]
            rows.append({"analysis": R.POST_HOC, "dataset": ds, "task": t, "model": m, "imbalance": imb,
                         "config": "i0 (post hoc)" if rid in NEW_NH else "final (planned)",
                         "brier_model": b.loc["brier_model", "estimate"],
                         "brier_constant": b.loc["brier_constant", "estimate"], "diff_model_minus_constant": d.estimate,
                         "ci_low": d.ci_low, "ci_high": d.ci_high,
                         "conclusion": "better than constant" if d.ci_high < 0 else
                         ("worse than constant" if d.ci_low > 0 else "not distinguishable from constant")})
    out = pd.DataFrame(rows).sort_values(["dataset", "task", "config", "model"])
    out.to_csv(OUT_A2 / "a2_brier_vs_constant.csv", index=False)
    print(out.round(4).to_string())
    return out


# ---------------------------------------------------------------- 2. calibration flags
def calibration_flags():
    path = OUT_A3 / "a3_calibration_slope_intercept.csv"
    cal = pd.read_csv(path)
    ideal = np.where(cal["statistic"] == "cal_slope", 1.0, 0.0)
    excl = (cal["ci_low"] > ideal) | (cal["ci_high"] < ideal)
    cal["ci_excludes_ideal"] = excl
    slope = cal["statistic"] == "cal_slope"
    cal["reading"] = np.select(
        [slope & excl & (cal["estimate"] < 1), slope & excl & (cal["estimate"] > 1),
         ~slope & excl & (cal["estimate"] < 0), ~slope & excl & (cal["estimate"] > 0)],
        ["predictions too extreme (ci excludes 1)", "predictions too moderate (ci excludes 1)",
         "overestimates risk on average (ci excludes 0)", "underestimates risk on average (ci excludes 0)"],
        "consistent with ideal (ci includes ideal)")
    cal.to_csv(path, index=False)
    print(cal[["dataset", "task", "config", "model", "class", "statistic", "estimate", "ci_low", "ci_high",
               "reading"]].round(2).to_string())
    return cal


# ---------------------------------------------------------------- 3. difference audit
def _s(path):
    return pd.read_csv(path).set_index("run_id")


def audit():
    s3, n3 = _s(RES / "03_task_feature" / "summary.csv"), _s(NH / "03_task_feature" / "summary.csv")
    s4 = _s(RES / "04_imbalance" / "summary.csv")
    s5, n5 = _s(RES / "05_model_tuning" / "summary.csv"), _s(NH / "05_model_tuning" / "summary.csv")
    s6 = pd.read_csv(RES / "06_data_efficiency" / "summary.csv")
    n6 = pd.read_csv(NH / "06_data_efficiency" / "summary.csv")
    rows = []

    def add(stmt, where, stated, a, b, la, lb):
        rows.append({"statement": stmt, "source": where, "stated": stated, "a": la, "b": lb, "value_a": a,
                     "value_b": b, "diff_unrounded": a - b, "diff_of_rounded": round(a, 3) - round(b, 3)})

    r = lambda t, f, m, i="i0", tu="default": M.Run(t, f, m, i, tu).id
    # stage 1: f2 - f1, dev cv, default i0
    for ds, s in [("Shanghai", s3), ("NHANES", n3)]:
        for m in M.MODELS:
            stated = {("Shanghai", "lr"): 0.024}.get((ds, m))
            add(f"{ds} f2 - f1 {M.MODEL_NAMES[m]} (dev, t1)", "result.md s6", stated,
                s.loc[r("t1", "f2", m), "auroc_mean"], s.loc[r("t1", "f1", m), "auroc_mean"], "f2", "f1")
    # balancing: NHANES LR i0 - i3 (stated 0.017 as the loss from class weights)
    for m in ["lr", "rf", "xgb"]:
        add(f"NHANES {M.MODEL_NAMES[m]} i0 - i3 (dev, t1, default)", "result.md s7",
            0.017 if m == "lr" else None, n3.loc[r("t1", "f2", m), "auroc_mean"],
            n3.loc[r("t1", "f2", m, "i3"), "auroc_mean"], "i0", "i3")
    # threshold gain t_f1 - d_f1 (default i0, f2, t1); stated ranges 0.053-0.130 and 0.052-0.148
    for ds, s in [("Shanghai", s4), ("NHANES", n3)]:
        for m in M.MODELS:
            k = r("t1", "f2", m)
            add(f"{ds} threshold gain F1 {M.MODEL_NAMES[m]} (dev, t1, default i0)", "result.md s8 summary",
                None, s.loc[k, "t_f1_macro_mean"], s.loc[k, "d_f1_macro_mean"], "tuned rule", "argmax")
    # tuning gain xgb (stated about 0.02 in both)
    for ds, s, imb in [("Shanghai", s5, "i0"), ("NHANES", n5, "i3")]:
        add(f"{ds} XGBoost tuned - default (dev, t1)", "result.md s8", 0.02,
            s.loc[r("t1", "f2", "xgb", imb, "tuned"), "auroc_mean"], s.loc[r("t1", "f2", "xgb", imb), "auroc_mean"],
            "tuned", "default")
    # learning curves (dev): TabPFN - LR at 250 (about 0.08) and full (NHANES 0.007); TabPFN 500 vs LR 2000
    for ds, s in [("Shanghai", s6), ("NHANES", n6)]:
        g = s[s["task"] == "t1"].set_index(["model", "size_label"])["auroc_mean"]
        for size, stated in [("250", 0.08), ("full", 0.007 if ds == "NHANES" else None)]:
            add(f"{ds} TabPFN - LR at n={size} (dev, t1)", "result.md s10", stated, g[("tabpfn", size)],
                g[("lr", size)], "TabPFN", "LR")
        add(f"{ds} TabPFN n=500 - LR n=2000 (dev, t1)", "result.md s10 ('matches', a claim, checked in Part B)", None,
            g[("tabpfn", "500")],
            g[("lr", "2000")], "TabPFN 500", "LR 2000")
    # test: every comparison of notebooks 08 / 09 (paper section on the test set)
    for ds, path in [("Shanghai", RES / "08_final_evaluation"), ("NHANES", NH / "08_final_evaluation")]:
        tm = pd.read_csv(path / "test_metrics_ci.csv")
        auc = tm[tm["metric"] == "auroc"].set_index("run_id")["estimate"]
        fin = pd.read_csv(path / "final_params.csv")["run_id"]
        for t in ["t1", "t2"]:
            ids = {x.split("__")[2]: x for x in fin if x.startswith(f"{t}__f2__")}
            for m in ["rf", "xgb", "tabpfn"]:
                stated = 0.029 if (ds, t, m) == ("NHANES", "t1", "tabpfn") else None
                add(f"{ds} test {t} {M.MODEL_NAMES[m]} - LR (macro AUROC)", "paper test section", stated,
                    auc[ids[m]], auc[ids["lr"]], ids[m], ids["lr"])
            if t == "t2":
                for m in M.MODELS:
                    add(f"{ds} test t2 {M.MODEL_NAMES[m]} - CDRS", "paper test section", None, auc[ids[m]],
                        auc["t2__cdrs__cdrs__i0__default"], ids[m], "cdrs")
    # revision results
    a1 = pd.read_csv(R.OUT / "A1_nhanes_lr_i0" / "a1_tabpfn_vs_comparators.csv")
    for _, x in a1[a1["test"] == "paired bootstrap auroc"].iterrows():
        rows.append({"statement": f"NHANES test t1 {x.comparison} (macro AUROC)", "source": "revision A1",
                     "stated": 0.007 if "LR i0" in x.comparison else None, "diff_unrounded": x["diff"]})
    a4 = pd.read_csv(R.OUT / "A4_daily_lab_correction" / "a4_paper_check.csv")
    rows.append({"statement": "Shanghai test t1 LR day-corrected - uncorrected (macro AUROC)", "source": "revision A4",
                 "stated": 0.010, "value_a": a4.loc[1, "reproduced"], "value_b": a4.loc[0, "reproduced"],
                 "diff_unrounded": a4.loc[2, "reproduced"],
                 "diff_of_rounded": round(a4.loc[1, "reproduced"], 3) - round(a4.loc[0, "reproduced"], 3)})
    out = pd.DataFrame(rows)
    out["diff_3dp"] = out["diff_unrounded"].round(3)
    out["diff_of_rounded_3dp"] = out["diff_of_rounded"].round(3)
    out["rounding_changes_3dp"] = (out["diff_3dp"] != out["diff_of_rounded_3dp"]).where(out["diff_of_rounded"].notna())
    out["stated_differs_from_unrounded"] = out["stated"].notna() & (
        (out["stated"].round(3) != out["diff_3dp"]) & ~((out["stated"] == 0.08) & (out["diff_unrounded"].round(2) == 0.08))
        & ~((out["stated"] == 0.02) & (out["diff_unrounded"].round(2) == 0.02)))
    out.insert(0, "analysis", R.POST_HOC)
    out.to_csv(OUT_A5 / "a5_difference_audit.csv", index=False)
    print(out[["statement", "stated", "diff_unrounded", "diff_of_rounded_3dp", "rounding_changes_3dp",
               "stated_differs_from_unrounded"]].round(4).to_string())
    return out


# ---------------------------------------------------------------- 4. class weights claim (NHANES t1)
def class_weight_check():
    rows = []
    _, test, _, _ = DATA["NHANES"]
    y = test["t1"].to_numpy()
    fin = R.saved_final("NHANES")
    for m in ["lr", "rf", "xgb"]:
        p0, p3 = NEW_NH[f"t1__f2__{m}__i0__tuned"]["proba"], fin[f"t1__f2__{m}__i3__tuned"]["proba"]
        for metric in ["auroc", "auroc_pre", "auroc_dm"]:
            bd = R.bootstrap_diff("t1", y, p0, p3, metric, n_boot=R.N_BOOT)
            rows.append({"analysis": R.POST_HOC, "setting": "test, final tuned models", "model": m, "metric": metric,
                         "i0": E.ranking_metrics("t1", y, p0)[metric], "i3": E.ranking_metrics("t1", y, p3)[metric],
                         "diff_i0_minus_i3": bd["diff"], "ci_low": bd["ci_low"], "ci_high": bd["ci_high"], "p": bd["p"],
                         "n_boot_used": bd["n_boot_used"],
                         "abs_diff_below_0.010": abs(bd["diff"]) < 0.010})
    fm = pd.read_csv(NH / "03_task_feature" / "fold_metrics.csv")
    for m in ["lr", "rf", "xgb"]:
        c = E.paired_comparisons(fm, [(m, M.Run("t1", "f2", m).id, M.Run("t1", "f2", m, "i3").id)], "auroc")
        x = c.iloc[0]
        rows.append({"analysis": R.POST_HOC, "setting": "dev cv, default models (15 folds)", "model": m,
                     "metric": "auroc", "i0": x.mean_a, "i3": x.mean_b, "diff_i0_minus_i3": x["diff"], "p": x.p,
                     "abs_diff_below_0.010": abs(x["diff"]) < 0.010})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_A5 / "a5_class_weight_check.csv", index=False)
    print(out.round(4).to_string())
    return out


if __name__ == "__main__":
    brier_vs_constant()
    calibration_flags()
    audit()
    class_weight_check()
