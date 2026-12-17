"""Revision Part B (post hoc): learning curves with tuned LR / RF / XGBoost baselines.

Same subsamples as notebook 06 / 09 stage 6: repeat 0 (5 folds), sizes 100-2000 with subsample seeds 0, 1, 2 and
strata = dev["t1"], plus the full training fold. Baselines are tuned (30 Optuna trials on an inner 3-fold cv of the
subsample only), thresholds=False, i0. TabPFN is NOT rerun: its default results and the old default baselines are
read from the existing checkpoints.

    .venv/Scripts/python.exe notebooks/13_revision_B_learning_curves.py fit [n_jobs]     # cpu, resumable
    .venv/Scripts/python.exe notebooks/13_revision_B_learning_curves.py analyze
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, plots as P, revision as R

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIZES = [100, 250, 500, 1000, 2000]
SEEDS = [0, 1, 2]
BASELINES = ["lr", "rf", "xgb"]
ORDER = [str(n) for n in SIZES] + ["full"]
OLD_CKPT = {"Shanghai": M.CHECKPOINTS, "NHANES": M.CHECKPOINTS / "nhanes"}
NEW_CKPT = {"Shanghai": R.CKPT / "shanghai" / "learning_curves", "NHANES": R.CKPT / "nhanes" / "learning_curves"}
OUT = R.out_dir("B_learning_curves")


def tuned_runs():
    runs = [M.Run(t, "f2", m, "i0", "tuned", thresholds=False) for t in ["t1", "t2"] for m in BASELINES]
    runs += [M.Run(t, "f2", m, "i0", "tuned", thresholds=False, train_size=n, sub_seed=s)
             for n in sorted(SIZES, reverse=True) for t in ["t1", "t2"] for m in BASELINES for s in SEEDS]
    return runs                                       # largest first, so the long jobs do not form the tail


def old_runs():
    """The runs of notebook 06 / 09 stage 6 (default models; full size with thresholds as there)."""
    runs = [M.Run(t, "f2", m, "i0", thresholds=False, train_size=n, sub_seed=s)
            for t in ["t1", "t2"] for m in M.MODELS for n in SIZES for s in SEEDS]
    return runs + [M.Run(t, "f2", m, "i0") for t in ["t1", "t2"] for m in M.MODELS]


def _safe_job(run, x, y, fold, strata, path):
    t0 = time.time()
    try:
        M._job(run, x, y, fold, R.N_TRIALS, strata, path)
        return None
    except Exception as e:  # noqa: BLE001
        return {"run_id": run.id, "repeat": fold["repeat"], "fold": fold["fold"], "error": f"{type(e).__name__}: {e}"[:300],
                "seconds": time.time() - t0}


def fit(n_jobs):
    failures = []
    for ds in R.DATASETS:
        dev, _, settings, folds = R.load(ds)
        folds0 = [f for f in folds if f["repeat"] == 0]
        strata = dev["t1"].to_numpy()
        ck = NEW_CKPT[ds]
        todo = []
        for r in tuned_runs():
            (ck / r.id).mkdir(parents=True, exist_ok=True)
            for f in folds0:
                p = ck / r.id / f"r{f['repeat']}_f{f['fold']}.joblib"
                if not p.exists():
                    todo.append((r, f, p))
        print(f"{ds}: {len(todo)} fold jobs to run with n_jobs={n_jobs}", flush=True)
        t0 = time.time()
        x = dev[settings["f2"]]
        ys = {t: dev[t].to_numpy() for t in ["t1", "t2"]}
        res = joblib.Parallel(n_jobs=n_jobs, verbose=5)(
            joblib.delayed(_safe_job)(r, x, ys[r.task], f, strata, p) for r, f, p in todo)
        failures += [dict(f, dataset=ds) for f in res if f is not None]
        print(f"{ds}: done in {time.time() - t0:.0f} s, {sum(f is not None for f in res)} failures", flush=True)
    path = OUT / "b_failures.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(failures)]).assign(analysis=R.POST_HOC).to_csv(path, index=False)


def _load(ck, runs, folds):
    out = []
    for r in runs:
        for f in folds:
            p = ck / r.id / f"r{f['repeat']}_f{f['fold']}.joblib"
            if p.exists():
                out.append(joblib.load(p))
    return out


def analyze():
    frames, counts = [], []
    for ds in R.DATASETS:
        dev, _, _, folds = R.load(ds)
        folds0 = [f for f in folds if f["repeat"] == 0]
        for label, ck, runs in [("tuned", NEW_CKPT[ds], tuned_runs()), ("default", OLD_CKPT[ds], old_runs())]:
            res = _load(ck, runs, folds0)
            fm, _, par = M.collect(res, dev)
            fm["dataset"], fm["baseline_tuning"] = ds, label
            frames.append(fm)
            par = par.merge(fm[["run_id", "repeat", "fold", "task", "train_size", "sub_seed", "model"]],
                            on=["run_id", "repeat", "fold"])
            par["dataset"], par["baseline_tuning"] = ds, label
            counts.append(par)
    fm = pd.concat(frames, ignore_index=True)
    fm["size_label"] = fm["train_size"].map(lambda n: "full" if pd.isna(n) else str(int(n)))
    fm["arm"] = np.where(fm["model"] == "tabpfn", "tabpfn default",
                         fm["model"].map(M.MODEL_NAMES) + " " + fm["baseline_tuning"])
    fm.insert(0, "analysis", R.POST_HOC)
    fm.to_csv(OUT / "b_fold_metrics.csv", index=False)

    # expected job count and DM cases per size
    par = pd.concat(counts, ignore_index=True)
    par = par[par["task"] == "t1"]
    tc = pd.DataFrame(par["train_counts"].map(json.loads).tolist(), columns=["NGR", "Prediabetes", "DM"])
    tc["dataset"], tc["size_label"] = par["dataset"].to_numpy(), par["train_size"].map(
        lambda n: "full" if pd.isna(n) else str(int(n))).to_numpy()
    cc = tc.groupby(["dataset", "size_label"]).agg(["min", "max"])
    cc.columns = [f"{a}_{b}" for a, b in cc.columns]
    cc = cc.reset_index()
    cc.insert(0, "analysis", R.POST_HOC)
    cc.to_csv(OUT / "b_class_counts.csv", index=False)

    # per size: mean / sd of auroc per arm
    metrics = {"t1": ["auroc", "auprc_dm"], "t2": ["auroc", "auprc"]}
    rows = []
    for (ds, t, size, arm), g in fm.groupby(["dataset", "task", "size_label", "arm"]):
        for metric in metrics[t]:
            rows.append({"analysis": R.POST_HOC, "dataset": ds, "task": t, "size": size, "arm": arm, "metric": metric,
                         "n": len(g), "mean": g[metric].mean(), "sd": g[metric].std(), "n_train_mean": g["n_train"].mean()})
    summ = pd.DataFrame(rows)
    summ["size"] = pd.Categorical(summ["size"], ORDER, ordered=True)
    summ = summ.sort_values(["dataset", "task", "metric", "arm", "size"])
    summ.to_csv(OUT / "b_summary.csv", index=False)

    # paired differences per (fold, seed): TabPFN - tuned baseline, TabPFN - default baseline, tuned - default
    rows = []
    for (ds, t), g in fm.groupby(["dataset", "task"]):
        for metric in metrics[t]:
            w = g.assign(seed=g["sub_seed"].where(g["size_label"] != "full", 0)).pivot_table(
                index=["size_label", "seed", "fold"], columns="arm", values=metric)
            for m in BASELINES:
                nm = M.MODEL_NAMES[m]
                pairs = [(f"TabPFN - {nm} tuned", "tabpfn default", f"{nm} tuned"),
                         (f"TabPFN - {nm} default", "tabpfn default", f"{nm} default"),
                         (f"{nm} tuned - {nm} default", f"{nm} tuned", f"{nm} default")]
                for label, a, b in pairs:
                    if a not in w or b not in w:
                        continue
                    d = (w[a] - w[b]).dropna()
                    for size, dd in d.groupby(level="size_label"):
                        rows.append({"analysis": R.POST_HOC, "dataset": ds, "task": t, "metric": metric,
                                     "comparison": label, "size": size, "n_pairs": len(dd), "mean_diff": dd.mean(),
                                     "sd_diff": dd.std(), "wins_a": int((dd > 0).sum()), "ties": int((dd == 0).sum()),
                                     "wins_b": int((dd < 0).sum())})
    gaps = pd.DataFrame(rows)
    gaps["size"] = pd.Categorical(gaps["size"], ORDER, ordered=True)
    gaps = gaps.sort_values(["dataset", "task", "metric", "comparison", "size"])
    gaps.to_csv(OUT / "b_gaps.csv", index=False)

    # claim 3: TabPFN at n = 500 vs LR (tuned and default) at n = 2000, paired by fold and seed
    rows = []
    for (ds, t), g in fm.groupby(["dataset", "task"]):
        tab = g[(g["arm"] == "tabpfn default") & (g["size_label"] == "500")].set_index(["fold", "sub_seed"])["auroc"]
        for arm in ["LR tuned", "LR default"]:
            lr = g[(g["arm"] == arm) & (g["size_label"] == "2000")].set_index(["fold", "sub_seed"])["auroc"]
            d = (tab - lr).dropna()
            rows.append({"analysis": R.POST_HOC, "dataset": ds, "task": t, "comparison": f"TabPFN n=500 - {arm} n=2000",
                         "tabpfn_500_mean": tab.mean(), "lr_2000_mean": lr.mean(), "mean_diff": d.mean(),
                         "sd_diff": d.std(), "wins_tabpfn": int((d > 0).sum()), "n_pairs": len(d)})
    pd.DataFrame(rows).to_csv(OUT / "b_tabpfn500_vs_lr2000.csv", index=False)

    # readable table: auroc mean (sd) per arm and size
    a = summ[summ["metric"] == "auroc"].copy()
    a["cell"] = a["mean"].map("{:.3f}".format) + " (" + a["sd"].map("{:.3f}".format) + ")"
    wide = a.pivot_table(index=["dataset", "task", "arm"], columns="size", values="cell", aggfunc="first", observed=True)
    wide.to_csv(OUT / "b_auroc_table.csv")
    print(wide.to_string())
    print(gaps[(gaps["metric"] == "auroc") & gaps["comparison"].str.startswith("TabPFN -")].round(4).to_string())
    print(cc.to_string())
    figure(summ)


def figure(summ):
    panels = [("t1", "auroc"), ("t1", "auprc_dm"), ("t2", "auroc"), ("t2", "auprc")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.4))
    for row, ds in enumerate(R.DATASETS):
        for ax, (t, metric) in zip(axes[row], panels):
            s = summ[(summ["dataset"] == ds) & (summ["task"] == t) & (summ["metric"] == metric)]
            for m in M.MODELS:
                for tuning, ls, mk in [("tuned", "-", "o"), ("default", "--", "s")]:
                    arm = "tabpfn default" if m == "tabpfn" else f"{M.MODEL_NAMES[m]} {tuning}"
                    if m == "tabpfn" and tuning == "tuned":
                        continue
                    g = s[s["arm"] == arm].sort_values("n_train_mean")
                    if g.empty:
                        continue
                    ax.plot(g["n_train_mean"], g["mean"], ls="-" if m == "tabpfn" else ls, marker=mk,
                            color=P.MODEL_COLORS[m], lw=2.2 if m == "tabpfn" else 1.6,
                            mfc="white" if tuning == "default" and m != "tabpfn" else P.MODEL_COLORS[m],
                            label=("TabPFN (default)" if m == "tabpfn" else f"{M.MODEL_NAMES[m]} {tuning}"))
                    if m == "tabpfn" or tuning == "tuned":
                        ax.fill_between(g["n_train_mean"], g["mean"] - g["sd"], g["mean"] + g["sd"],
                                        color=P.MODEL_COLORS[m], alpha=0.08, lw=0)
            ax.set_xscale("log")
            ax.set_xlabel("training size")
            ax.set_title(f"{ds} {t}: {metric}")
        axes[row, 0].set_ylabel("mean over 5 folds x 3 seeds (band = sd)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Learning curves on f2 (i0): tuned baselines solid, default baselines dashed, TabPFN default (post hoc)",
                 y=1.01)
    fig.tight_layout()
    R.save_fig(fig, OUT / "figures" / "b_learning_curves_tuned_vs_default")
    plt.close(fig)


if __name__ == "__main__":
    P.setup()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd == "fit":
        fit(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    else:
        analyze()
