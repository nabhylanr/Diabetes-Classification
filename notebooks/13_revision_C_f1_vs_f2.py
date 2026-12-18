"""Revision Part C (post hoc): f1 vs f2 on the test set.

Final f1 models on the whole dev set, same budget (30 trials, TabPFN too) and the same imbalance strategy as each
model's final f2 configuration (final_params.csv). NHANES t1 also gets f1 with i0, paired with the i0 f2 models of A1.
f2 - f1 differences by paired bootstrap (1,000 resamples, same people) with Holm over the four models within each
dataset, task and metric.

    .venv/Scripts/python.exe notebooks/13_revision_C_f1_vs_f2.py fit-cpu [n_jobs]
    .venv/Scripts/python.exe notebooks/13_revision_C_f1_vs_f2.py fit-tabpfn
    .venv/Scripts/python.exe notebooks/13_revision_C_f1_vs_f2.py analyze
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

OUT = R.out_dir("C_f1_vs_f2")
CK = {"Shanghai": R.CKPT / "shanghai" / "final", "NHANES": R.CKPT / "nhanes" / "final"}
METRICS = {"t1": ["auroc", "auroc_dm", "auroc_pre", "auprc_dm", "auprc_pre"], "t2": ["auroc", "auprc"]}


def f2_configs(ds):
    """(task, model, imbalance) of the paper's final f2 models."""
    ids = pd.read_csv(R.DATASETS[ds]["results"] / "final_params.csv")["run_id"]
    out = []
    for rid in ids:
        t, f, m, i, _ = rid.split("__")
        if f == "f2":
            out.append((t, m, i))
    return out


def f1_runs(ds):
    runs = [M.Run(t, "f1", m, i, "tuned") for t, m, i in f2_configs(ds)]
    if ds == "NHANES":
        runs += [M.Run("t1", "f1", m, "i0", "tuned") for m in ["lr", "rf", "xgb"]]
    return list(dict.fromkeys(runs))


def fit(kind, n_jobs=4):
    for ds in R.DATASETS:
        dev, test, settings, _ = R.load(ds)
        runs = [r for r in f1_runs(ds) if (r.model == "tabpfn") == (kind == "tabpfn")]
        if kind == "tabpfn":
            if not M.tabpfn_available():
                print("TabPFN not available, skipped")
                return
            for r in runs:
                print(ds, r.id, flush=True)
                R.fit_final(r, dev, test, settings, CK[ds])
        else:
            joblib.Parallel(n_jobs=n_jobs, verbose=5)(
                joblib.delayed(R.fit_final)(r, dev, test, settings, CK[ds]) for r in runs)


def analyze():
    rows, preds, params = [], [], []
    for ds in R.DATASETS:
        dev, test, settings, _ = R.load(ds)
        f2 = R.saved_final(ds)
        new = {p.stem: joblib.load(p) for p in CK[ds].glob("*.joblib")}
        for r in f1_runs(ds):
            if r.id not in new:
                print("missing", ds, r.id)
                continue
            f1fit = new[r.id]
            f2id = M.Run(r.task, "f2", r.model, r.imbalance, "tuned").id
            f2fit = f2.get(f2id, new.get(f2id))                # NHANES t1 i0 f2 models come from A1
            if f2fit is None:
                print("no f2 partner for", ds, r.id)
                continue
            y = test[r.task].to_numpy()
            fam = "final config (planned imbalance)" if f2id in f2 else "i0 (post hoc, pairs with A1)"
            if r.model == "tabpfn" and ds == "NHANES" and r.task == "t1":
                fam = "final config (planned imbalance)"
            for metric in METRICS[r.task]:
                bd = R.bootstrap_diff(r.task, y, f2fit["proba"], f1fit["proba"], metric, n_boot=R.N_BOOT)
                f1v = E.ranking_metrics(r.task, y, f1fit["proba"])[metric]
                rows.append({"analysis": R.POST_HOC, "dataset": ds, "task": r.task, "model": r.model,
                             "imbalance": r.imbalance, "family": fam, "metric": metric, "f2": f1v + bd["diff"],
                             "f1": f1v, **bd})
            preds.append(R.predictions_frame(r.id, r.task, test["NO"], y, f1fit["proba"], f1fit["rule_tuned"],
                                             f1fit["rule_default"]).assign(dataset=ds))
            params.append({"dataset": ds, "run_id": r.id, "params": str(f1fit["params"]),
                           "rule_tuned": str(f1fit["rule_tuned"]), "seconds": f1fit["seconds"]})
    res = pd.DataFrame(rows)
    res = R.holm_by(res, ["dataset", "task", "family", "metric"])
    res["conclusion"] = np.where(res["ci_low"] > 0, "f2 better on the test set",
                                 np.where(res["ci_high"] < 0, "f1 better on the test set",
                                          "not demonstrated on the test set"))
    res.to_csv(OUT / "c_f2_minus_f1.csv", index=False)
    pd.concat(preds).to_csv(OUT / "test_predictions_f1.csv.gz", index=False)
    pd.DataFrame(params).to_csv(OUT / "c_f1_params.csv", index=False)
    show = res.assign(cell=res.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}), "
                                               f"p_holm {R.fmt_p(r.p_holm)}", axis=1))
    wide = show.pivot_table(index=["dataset", "task", "family", "model", "imbalance"], columns="metric", values="cell",
                            aggfunc="first")
    wide.to_csv(OUT / "c_f2_minus_f1_table.csv")
    print(wide.to_string())


def ggt_check(limit=200):
    """Post hoc: Shanghai f2 - f1 DM AUPRC (t1 auprc_dm, t2 auprc) after excluding test people with GGT > limit U/L.

    Same fitted models, evaluation subset only (nothing is refit). People with missing GGT are kept.
    """
    dev, test, settings, _ = R.load("Shanghai")
    f2 = R.saved_final("Shanghai")
    new = {p.stem: joblib.load(p) for p in CK["Shanghai"].glob("*.joblib")}
    keep = ~(test["GGT"] > limit).to_numpy()
    rows, counts = [], []
    for t in ["t1", "t2"]:
        y = test[t].to_numpy()
        dm = (test["t1"].to_numpy() == 2)
        counts.append({"analysis": R.POST_HOC, "task": t, "ggt_limit": limit, "n_test": len(y),
                       "n_removed": int((~keep).sum()), "dm_removed": int((dm & ~keep).sum()), "dm_total": int(dm.sum()),
                       "n_kept": int(keep.sum()), "dm_kept": int((dm & keep).sum()),
                       "ggt_missing_kept": int(test["GGT"].isna().sum())})
        metric = "auprc_dm" if t == "t1" else "auprc"
        for r in [x for x in f1_runs("Shanghai") if x.task == t]:
            p2 = f2[M.Run(t, "f2", r.model, r.imbalance, "tuned").id]["proba"]
            p1 = new[r.id]["proba"]
            for subset, m in [("all test", np.ones(len(y), bool)), (f"GGT <= {limit} (or missing)", keep)]:
                bd = R.bootstrap_diff(t, y[m], p2[m], p1[m], metric, n_boot=R.N_BOOT)
                v1 = E.ranking_metrics(t, y[m], p1[m])[metric]
                rows.append({"analysis": R.POST_HOC, "task": t, "model": r.model, "imbalance": r.imbalance,
                             "subset": subset, "metric": metric, "n": int(m.sum()), "dm_cases": int((dm & m).sum()),
                             "f1": v1, "f2": v1 + bd["diff"], **bd})
    res = R.holm_by(pd.DataFrame(rows), ["task", "subset"])
    res.to_csv(OUT / "c_ggt_check.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "c_ggt_check_counts.csv", index=False)
    print(pd.DataFrame(counts).to_string())
    print(res.round(4).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd == "ggt":
        ggt_check()
        sys.exit()
    if cmd == "fit-cpu":
        fit("cpu", int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "fit-tabpfn":
        fit("tabpfn")
    else:
        analyze()
