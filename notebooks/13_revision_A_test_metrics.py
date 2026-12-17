"""Revision Part A (post hoc, no new TabPFN runs).

A1  NHANES t1 f2 LR / RF / XGBoost without class weights (i0), final fit as in notebook 09; TabPFN vs LR i0.
A2  Test metrics missing from the paper (AUPRC with prevalence baseline, Brier and its constant-predictor reference,
    sensitivity at 80% specificity, per-class recall / precision, confusion matrices), all with 95% bootstrap cis.
A3  Calibration slope / intercept per class (raw probabilities) and calibration plots.
A4  Shanghai: subtract the median of each examination day from every lab value, refit the final t1 f2 LR.

Run from the repo root:  .venv/Scripts/python.exe notebooks/13_revision_A_test_metrics.py
Resumes from checkpoints in results/checkpoints/revision/. Writes only to results/13_revision/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, plots as P, revision as R

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P.setup()
PAPER_A1 = {"auroc": 0.769, "auroc_pre": 0.717, "f1_macro": 0.489}    # NHANES t1 f2 LR i0 (macro F1: tuned rule)
PAPER_A4 = {"auroc_before": 0.690, "auroc_after": 0.700, "diff_ci_low": 0.001, "diff_ci_high": 0.019}
CAL_BINS = {"Shanghai": 5, "NHANES": 10}
SHIFTED = {"i1": "random oversampling", "i3": "class weights"}

DATA = {name: R.load(name) for name in R.DATASETS}
CK_NH = R.CKPT / "nhanes" / "final"
CK_SH = R.CKPT / "shanghai" / "final"


# ---------------------------------------------------------------- A4 input: daily lab correction
def lab_columns(settings, dev):
    """Group B columns of f2 that are not binary (HbsAg and HCVAb are 0/1 markers and stay as they are)."""
    b = [c for c in settings["f2"] if c not in settings["f1"]]
    return [c for c in b if dev[c].dropna().nunique() > 2]


def day_centred(df, cols):
    """Subtract the median of the examination day (column Data) from each lab value. No labels used.
    Called separately on dev and on test, so test rows never enter a dev median."""
    out = df.copy()
    out[cols] = df[cols] - df.groupby("Data")[cols].transform("median")
    return out


def fit_jobs():
    """All new final fits of Part A (3 NHANES i0 + 1 Shanghai day-corrected LR), in parallel on the cpu."""
    jobs = []
    dev, test, settings, _ = DATA["NHANES"]
    for m in ["lr", "rf", "xgb"]:
        jobs.append((M.Run("t1", "f2", m, "i0", "tuned"), dev, test, settings, CK_NH, {}))
    dev, test, settings, _ = DATA["Shanghai"]
    cols = settings["f2"]
    labs = lab_columns(settings, dev)
    jobs.append((M.Run("t1", "f2", "lr", "i0", "tuned"), dev, test, settings, CK_SH,
                 {"x_dev": day_centred(dev, labs)[cols], "x_test": day_centred(test, labs)[cols],
                  "tag": "daycentred"}))
    out = joblib.Parallel(n_jobs=len(jobs))(
        joblib.delayed(R.fit_final)(run, dv, te, st, ck, **kw) for run, dv, te, st, ck, kw in jobs)
    return {o["run_id"]: o for o in out}, labs


# ---------------------------------------------------------------- model entries used by A2 and A3
def entries(new):
    """One row per (dataset, model) whose test predictions are evaluated: paper finals (f2 + CDRS) + NHANES t1 i0."""
    rows = []
    for ds in R.DATASETS:
        dev, test, settings, _ = DATA[ds]
        for rid, f in R.saved_final(ds).items():
            task, feat, model, imb, _ = rid.split("__")
            if feat not in ("f2", "cdrs"):
                continue
            rows.append({"dataset": ds, "run_id": rid, "task": task, "model": model, "imbalance": imb,
                         "config": "final (planned)", "fit": f, "y": test[task].to_numpy(), "ids": test["NO"],
                         "dev_y": dev[task].to_numpy()})
        if ds == "NHANES":
            for rid, f in new.items():
                if rid.startswith("t1__f2__") and "__daycentred" not in rid:
                    rows.append({"dataset": ds, "run_id": rid, "task": "t1", "model": rid.split("__")[2],
                                 "imbalance": "i0", "config": "i0 (post hoc)", "fit": f, "y": test["t1"].to_numpy(),
                                 "ids": test["NO"], "dev_y": dev["t1"].to_numpy()})
    return rows


# ---------------------------------------------------------------- A1
def a1(new):
    out = R.out_dir("A1_nhanes_lr_i0")
    _, test, _, _ = DATA["NHANES"]
    y = test["t1"].to_numpy()
    fin = R.saved_final("NHANES")
    rows, cis = [], []
    for rid, f in new.items():
        if "__daycentred" in rid:
            continue
        ci = E.bootstrap_ci("t1", y, f["proba"], f["rule_tuned"], n_boot=R.N_BOOT, seed=0)
        ci_d = E.bootstrap_ci("t1", y, f["proba"], f["rule_default"], n_boot=R.N_BOOT, seed=0)
        cis.append(ci.reset_index(names="metric").assign(run_id=rid, rule="tuned"))
        cis.append(ci_d.reset_index(names="metric").assign(run_id=rid, rule="default (argmax)"))
        if rid.startswith("t1__f2__lr__"):
            for metric, paper in PAPER_A1.items():
                r = ci.loc[metric]
                rows.append({"analysis": R.POST_HOC, "run_id": rid, "metric": metric, "paper": paper,
                             "reproduced": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                             "matches_paper_3dp": round(r.estimate, 3) == paper})
    check = pd.DataFrame(rows)
    check.to_csv(out / "a1_paper_check.csv", index=False)
    pd.concat(cis).assign(analysis=R.POST_HOC).to_csv(out / "a1_test_metrics_ci.csv", index=False)

    # TabPFN (saved) vs each comparator: LR i3 (planned final) and LR / RF / XGBoost i0 (post hoc)
    tab = fin["t1__f2__tabpfn__i0__tuned"]["proba"]
    comps = [("LR i3 (planned)", fin["t1__f2__lr__i3__tuned"]["proba"]),
             ("RF i3 (planned)", fin["t1__f2__rf__i3__tuned"]["proba"]),
             ("XGBoost i3 (planned)", fin["t1__f2__xgb__i3__tuned"]["proba"])]
    comps += [(f"{M.MODEL_NAMES[m]} i0 (post hoc)", new[f"t1__f2__{m}__i0__tuned"]["proba"]) for m in ["lr", "rf", "xgb"]]
    rows = []
    for label, pb in comps:
        for metric in ["auroc", "auroc_pre", "auroc_dm"]:
            bd = E.bootstrap_diff("t1", y, tab, pb, metric, n_boot=R.N_BOOT)
            rows.append({"comparison": f"TabPFN - {label}", "test": f"paired bootstrap {metric}", **bd})
        dl = R.delong_ci((y == 2).astype(int), tab[:, 2], pb[:, 2])
        rows.append({"comparison": f"TabPFN - {label}", "test": "delong dm-vs-rest auroc", **dl})
    comp = pd.DataFrame(rows)
    comp["family"] = np.where(comp["comparison"].str.contains("planned"), "planned comparators", "i0 comparators")
    comp = R.holm_by(comp, ["family", "test"])
    comp.insert(0, "analysis", R.POST_HOC)
    comp.to_csv(out / "a1_tabpfn_vs_comparators.csv", index=False)

    preds = [R.predictions_frame(rid, "t1", test["NO"], y, f["proba"], f["rule_tuned"], f["rule_default"])
             for rid, f in new.items() if "__daycentred" not in rid]
    pd.concat(preds).to_csv(out / "test_predictions_i0.csv.gz", index=False)
    pd.DataFrame([{"run_id": k, "params": str(v["params"]), "rule_tuned": str(v["rule_tuned"]),
                   "seconds": v["seconds"]} for k, v in new.items()]).to_csv(out / "a1_params.csv", index=False)
    print("\nA1 paper check\n", check.round(4).to_string())
    print("\nA1 TabPFN vs comparators\n", comp.round(4).to_string())
    return check, comp


# ---------------------------------------------------------------- A2
SHOW = {"t1": ["auroc", "auroc_ngr", "auroc_pre", "auroc_dm", "auprc_ngr", "auprc_pre", "auprc_dm", "brier",
               "sens_at_spec80_ngr", "sens_at_spec80_pre", "sens_at_spec80_dm", "f1_macro", "recall_ngr",
               "recall_pre", "recall_dm", "precision_ngr", "precision_pre", "precision_dm"],
        "t2": ["auroc", "auprc", "brier", "sens_at_spec80", "f1_macro", "recall", "precision", "specificity", "npv"]}


def a2(ents):
    out = R.out_dir("A2_test_metrics")
    old = {ds: pd.read_csv(R.DATASETS[ds]["results"] / "test_metrics_ci.csv") for ds in R.DATASETS}
    long, cms, refs = [], [], []
    for e in ents:
        t, y, p, f = e["task"], e["y"], e["fit"]["proba"], e["fit"]
        o = old[e["dataset"]]
        o = o[o["run_id"] == e["run_id"]]
        if e["config"].startswith("final") and len(o):
            base = o.set_index("metric")[["estimate", "ci_low", "ci_high"]].assign(source="test_metrics_ci.csv")
        else:
            base = E.bootstrap_ci(t, y, p, f["rule_tuned"], n_boot=R.N_BOOT, seed=0).assign(source="computed (same method)")
        extra = R.bootstrap(t, y, p, lambda yy, pp: R.extra_metrics(t, yy, pp, f["rule_tuned"])).drop(
            columns="n_boot_used").assign(source="computed (same resamples)")
        m = pd.concat([base, extra])
        m = m[m.index.isin(SHOW[t])].reset_index(names="metric")
        info = {k: e[k] for k in ["dataset", "run_id", "task", "model", "imbalance", "config"]}
        long.append(m.assign(**info))
        # auprc baselines = class prevalence on test
        for k, n in (enumerate(E.CLASS) if t == "t1" else [(1, "dm")]):
            long.append(pd.DataFrame([{**info, "metric": f"auprc_baseline_{n}" if t == "t1" else "auprc_baseline",
                                       "estimate": float(np.mean(y == k)), "source": "test prevalence"}]))
        # confusion matrix under the tuned rule (counts and % of each true class)
        pred = E.apply_rule(t, p, f["rule_tuned"])
        labels = [0, 1, 2] if t == "t1" else [0, 1]
        names = ["NGR", "Prediabetes", "DM"] if t == "t1" else ["not DM", "DM"]
        cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).reindex(
            index=labels, columns=labels, fill_value=0)
        for i, ti in enumerate(labels):
            for j, pj in enumerate(labels):
                cms.append({**info, "true": names[i], "pred": names[j], "count": int(cm.loc[ti, pj]),
                            "pct_of_true": 100 * cm.loc[ti, pj] / cm.loc[ti].sum()})
    # brier of a constant predictor = dev-set prevalence
    for ds in R.DATASETS:
        dev, test, _, _ = DATA[ds]
        for t in ["t1", "t2"]:
            y, ydev = test[t].to_numpy(), dev[t].to_numpy()
            prev = np.bincount(ydev, minlength=3) / len(ydev) if t == "t1" else ydev.mean()
            b = R.bootstrap(t, y, np.zeros(len(y)), lambda yy, _: {"brier": R.brier_constant(t, yy, prev)})
            refs.append({"analysis": R.POST_HOC, "dataset": ds, "task": t, "reference": "constant dev prevalence",
                         "dev_prevalence": str(np.round(prev, 4).tolist()), **b.loc["brier"].drop("n_boot_used")})
    long = pd.concat(long, ignore_index=True)
    long.insert(0, "analysis", R.POST_HOC)
    long.to_csv(out / "a2_test_metrics_long.csv", index=False)
    pd.DataFrame(refs).to_csv(out / "a2_brier_reference.csv", index=False)
    cms = pd.DataFrame(cms)
    cms.insert(0, "analysis", R.POST_HOC)
    cms.to_csv(out / "a2_confusion_matrices.csv", index=False)
    # readable wide tables
    long["cell"] = long.apply(lambda r: f"{r.estimate:.3f}" if pd.isna(r.get("ci_low")) else
                              f"{r.estimate:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})", axis=1)
    for t in ["t1", "t2"]:
        w = long[long["task"] == t].pivot_table(index=["dataset", "config", "model", "imbalance"], columns="metric",
                                                values="cell", aggfunc="first")
        cols = [c for c in SHOW[t] + [c for c in w.columns if c.startswith("auprc_baseline")] if c in w.columns]
        w = w[cols].reset_index()
        w.insert(0, "analysis", R.POST_HOC)
        w.to_csv(out / f"a2_{t}_table.csv", index=False)
        print(f"\nA2 {t}\n", w.to_string())
    print("\nA2 Brier reference\n", pd.DataFrame(refs).round(4).to_string())
    return long, cms


# ---------------------------------------------------------------- A3
def a3(ents):
    out = R.out_dir("A3_calibration")
    rows, bins = [], []
    for e in ents:
        if e["model"] == "cdrs":
            continue
        t, y, p = e["task"], e["y"], e["fit"]["proba"]
        c = R.bootstrap(t, y, p, lambda yy, pp: R.calibration_all(t, yy, pp)).drop(columns="n_boot_used")
        for key, r in c.iterrows():
            stat, cls = key.rsplit("_", 1)
            rows.append({"analysis": R.POST_HOC, "dataset": e["dataset"], "task": t, "model": e["model"],
                         "imbalance": e["imbalance"], "config": e["config"], "class": cls, "statistic": stat,
                         "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                         "shifted_by_design": SHIFTED.get(e["imbalance"], "")})
        for cls, k in ([("dm", 2), ("pre", 1)] if t == "t1" else [("dm", None)]):
            yy = (y == k).astype(int) if k is not None else y
            s = p[:, k] if k is not None else p
            b = R.calibration_bins(yy, s, CAL_BINS[e["dataset"]])
            bins.append(b.assign(analysis=R.POST_HOC, dataset=e["dataset"], task=t, model=e["model"],
                                 imbalance=e["imbalance"], config=e["config"], **{"class": cls}))
    cal = pd.DataFrame(rows)
    cal.to_csv(out / "a3_calibration_slope_intercept.csv", index=False)
    bins = pd.concat(bins, ignore_index=True)
    bins.to_csv(out / "a3_calibration_bins.csv", index=False)
    w = cal.assign(cell=cal.apply(lambda r: f"{r.estimate:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f})", axis=1)).pivot_table(
        index=["dataset", "task", "config", "model", "imbalance", "shifted_by_design"], columns=["class", "statistic"],
        values="cell", aggfunc="first")
    w.to_csv(out / "a3_calibration_table.csv")
    print("\nA3 calibration\n", w.to_string())

    panels = [("t1", "dm", "t1: DM"), ("t1", "pre", "t1: prediabetes"), ("t2", "dm", "t2: DM vs rest")]
    for ds in R.DATASETS:
        configs = ["final (planned)"] + (["i0 (post hoc)"] if ds == "NHANES" else [])
        fig, axes = plt.subplots(len(configs), 3, figsize=(15, 4.6 * len(configs)), squeeze=False)
        for row, cfg in enumerate(configs):
            for ax, (t, cls, title) in zip(axes[row], panels):
                sub = bins[(bins["dataset"] == ds) & (bins["task"] == t) & (bins["class"] == cls)]
                if cfg != "final (planned)" and t == "t2":      # t2 finals are already i0: nothing new to show
                    sub = sub.iloc[:0]
                elif cfg != "final (planned)":
                    sub = sub[(sub["config"] == cfg) | ((sub["model"] == "tabpfn") & (sub["config"] == "final (planned)"))]
                else:
                    sub = sub[sub["config"] == cfg]
                if sub.empty:
                    ax.set_visible(False)
                    continue
                hi = 0
                for m in M.MODELS:
                    s = sub[sub["model"] == m]
                    if s.empty:
                        continue
                    imb = s["imbalance"].iloc[0]
                    flag = imb in SHIFTED
                    ax.errorbar(s["mean_pred"], s["observed"],
                                yerr=[s["observed"] - s["obs_low"], s["obs_high"] - s["observed"]],
                                marker="o", mfc="white" if flag else P.MODEL_COLORS[m], capsize=2, lw=1.4,
                                ls="--" if flag else "-", color=P.MODEL_COLORS[m],
                                label=f"{M.MODEL_NAMES[m]} {imb}" + (" (shifted by design)" if flag else ""))
                    hi = max(hi, s["mean_pred"].max(), s["obs_high"].max())
                ax.plot([0, hi], [0, hi], color=P.MUTED, ls=":", lw=1)
                ax.set_xlabel("mean predicted probability")
                ax.set_ylabel("observed fraction (95% Wilson interval)")
                ax.set_title(f"{ds} {title} - {cfg}")
                ax.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"{ds} test set, f2, raw probabilities, {CAL_BINS[ds]} quantile bins (post hoc)", y=1.01)
        fig.tight_layout()
        R.save_fig(fig, out / "figures" / f"a3_calibration_{ds.lower()}")
        plt.close(fig)
    return cal


# ---------------------------------------------------------------- A4
def a4(new, labs):
    out = R.out_dir("A4_daily_lab_correction")
    _, test, _, _ = DATA["Shanghai"]
    y = test["t1"].to_numpy()
    before = R.saved_final("Shanghai")["t1__f2__lr__i0__tuned"]
    after = new["t1__f2__lr__i0__tuned__daycentred"]
    pb, pa = before["proba"], after["proba"]
    auc_b = E.ranking_metrics("t1", y, pb)["auroc"]
    auc_a = E.ranking_metrics("t1", y, pa)["auroc"]
    bd = E.bootstrap_diff("t1", y, pa, pb, "auroc", n_boot=R.N_BOOT)
    dl = R.delong_ci((y == 2).astype(int), pa[:, 2], pb[:, 2])
    check = pd.DataFrame([
        {"quantity": "macro AUROC before (saved final LR)", "paper": PAPER_A4["auroc_before"], "reproduced": auc_b},
        {"quantity": "macro AUROC after day correction", "paper": PAPER_A4["auroc_after"], "reproduced": auc_a},
        {"quantity": "difference after - before", "paper": PAPER_A4["auroc_after"] - PAPER_A4["auroc_before"],
         "reproduced": bd["diff"]},
        {"quantity": "difference 95% CI low", "paper": PAPER_A4["diff_ci_low"], "reproduced": bd["ci_low"]},
        {"quantity": "difference 95% CI high", "paper": PAPER_A4["diff_ci_high"], "reproduced": bd["ci_high"]},
    ])
    check["matches_paper_3dp"] = check["reproduced"].round(3) == check["paper"].round(3)
    check.insert(0, "analysis", R.POST_HOC)
    check.to_csv(out / "a4_paper_check.csv", index=False)
    ci = E.bootstrap_ci("t1", y, pa, after["rule_tuned"], n_boot=R.N_BOOT, seed=0)
    ci.reset_index(names="metric").assign(analysis=R.POST_HOC, run_id=after["run_id"]).to_csv(
        out / "a4_test_metrics_ci.csv", index=False)
    pd.DataFrame([{"analysis": R.POST_HOC, "test": "paired bootstrap macro auroc (after - before)", **bd, "p_delong": None},
                  {"analysis": R.POST_HOC, "test": "delong dm-vs-rest auroc (after - before)", **dl}]).to_csv(
        out / "a4_comparison.csv", index=False)
    pd.DataFrame({"analysis": R.POST_HOC, "corrected_column": labs}).to_csv(out / "a4_corrected_columns.csv", index=False)
    R.predictions_frame(after["run_id"], "t1", test["NO"], y, pa, after["rule_tuned"], after["rule_default"]).to_csv(
        out / "test_predictions_daycentred.csv.gz", index=False)
    pd.DataFrame([{"run_id": after["run_id"], "params": str(after["params"]), "rule_tuned": str(after["rule_tuned"]),
                   "n_features_kept": len(after["features_kept"])}]).to_csv(out / "a4_params.csv", index=False)
    print("\nA4 paper check\n", check.round(4).to_string())
    print(f"corrected {len(labs)} lab columns; DeLong DM: {dl['diff']:.4f} ({dl['ci_low']:.4f} to {dl['ci_high']:.4f})")
    return check


if __name__ == "__main__":
    new, labs = fit_jobs()
    a1(new)
    a4(new, labs)
    ents = entries(new)
    a2(ents)
    a3(ents)
