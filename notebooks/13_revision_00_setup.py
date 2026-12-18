"""Revision step 0 (post hoc): environment record, sanity check of saved test predictions, runtime estimate.

Run from the repo root:  .venv/Scripts/python.exe notebooks/13_revision_00_setup.py
Writes only to results/13_revision/. Never prints secrets.
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, nhanes as N

import joblib
import numpy as np
import pandas as pd

OUT = D.RESULTS / "13_revision"
OUT.mkdir(parents=True, exist_ok=True)

# paper values (NHANES section) and expected t1 f2 macro AUROC
PAPER_VERSIONS = {"python": "3.12", "xgboost": "3.4", "tabpfn": "10.2.0", "sklearn": "1.9", "optuna": "5.1"}
EXPECTED = {("Shanghai", "lr"): 0.690, ("Shanghai", "tabpfn"): 0.693, ("NHANES", "lr"): 0.747, ("NHANES", "tabpfn"): 0.776}


def load_shanghai():
    dev, test, settings, folds = D.load_dev_test()
    return dev, test, settings, folds


def load_nhanes():
    dev, settings = N.load("dev")
    test, _ = N.load("test")
    folds = D.fold_indices(pd.read_csv(D.RESULTS / "09_nhanes" / "cv_folds.csv"), len(dev))
    return dev, test, settings, folds


def hardware():
    out = {"platform": platform.platform(), "cpu": platform.processor(), "logical_cores": os.cpu_count()}
    try:
        ps = ("$c=Get-CimInstance Win32_Processor; $s=Get-CimInstance Win32_ComputerSystem; "
              "\"$($c.Name)|$($c.NumberOfCores)|$($c.NumberOfLogicalProcessors)|$($s.TotalPhysicalMemory)\"")
        name, cores, logical, ram = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                                   text=True, timeout=60).stdout.strip().split("|")
        out |= {"cpu": name.strip(), "physical_cores": int(cores), "logical_cores": int(logical),
                "ram_gb": round(int(ram) / 2**30, 1)}
    except Exception as e:  # noqa: BLE001
        out["hardware_query_error"] = type(e).__name__
    import torch
    out["torch"] = torch.__version__
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out |= {"gpu": p.name, "vram_gb": round(p.total_memory / 2**30, 1), "cuda": torch.version.cuda}
    else:
        out["gpu"] = "none"
    return out


def environment():
    import imblearn
    import matplotlib
    import scipy
    v = M.versions() | {"imblearn": imblearn.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    hw = hardware()
    lines = ["# environment for the revision experiments (post hoc)", ""]
    lines += [f"{k}: {val}" for k, val in hw.items()]
    lines += [""] + [f"{k}: {val}" for k, val in v.items()]
    lines += ["", "comparison with the versions reported in the paper (NHANES section):"]
    for k, want in PAPER_VERSIONS.items():
        have = str(v[k])
        lines.append(f"  {k}: paper {want}, here {have} -> {'match' if have.startswith(want) else 'DIFFERENT'}")
    lines.append(f"\ntabpfn_available: {M.tabpfn_available()} (model version {M.TABPFN_VERSION}, "
                 f"device {M.tabpfn_device()})")
    (OUT / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def sanity():
    rows = []
    for name, d, ck in [("Shanghai", "08_final_evaluation", "final"),
                        ("NHANES", "09_nhanes/08_final_evaluation", "nhanes/final")]:
        pred = pd.read_csv(D.RESULTS / d / "test_predictions.csv.gz")
        for rid in [r for r in pred["run_id"].unique() if r.startswith("t1__f2__")]:
            s = pred[pred["run_id"] == rid]
            p_csv = s[["p_ngr", "p_pre", "p_dm"]].to_numpy()
            p_ck = joblib.load(M.CHECKPOINTS / ck / f"{rid}.joblib")["proba"]
            model = rid.split("__")[2]
            auc = E.ranking_metrics("t1", s["y"].to_numpy(), p_csv)["auroc"]
            exp = EXPECTED.get((name, model))
            rows.append({"analysis": "post hoc", "dataset": name, "run_id": rid, "n_test": len(s),
                         "macro_auroc_csv": auc,
                         "macro_auroc_checkpoint": E.ranking_metrics("t1", s["y"].to_numpy(), p_ck)["auroc"],
                         "max_abs_diff_csv_vs_checkpoint": float(np.abs(p_csv - p_ck).max()),
                         "paper_value": exp, "matches_paper_3dp": None if exp is None else round(auc, 3) == exp})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "step0_sanity_check.csv", index=False)
    print(out.round(4).to_string())
    return out


def _time_job(dataset, run, x, y, tr, va):
    t0 = time.time()
    try:
        out = M.train_predict(run, x.iloc[tr], y[tr], x.iloc[va], seed=42, n_trials=30)
        status = "ok"
    except Exception as e:  # noqa: BLE001
        status = f"failed: {type(e).__name__}"
    return {"dataset": dataset, "task": run.task, "features": run.features, "model": run.model,
            "tuning": run.tuning, "n_train": len(tr), "seconds": time.time() - t0, "status": status}


def timing():
    """Small jobs on fold 0 of repeat 0: tuned (30 trials) LR/RF/XGB at n = 500, 2000, full; one TabPFN fit."""
    from sklearn.model_selection import train_test_split
    rows = []
    for dataset, loader in [("Shanghai", load_shanghai), ("NHANES", load_nhanes)]:
        dev, test, settings, folds = loader()
        f0 = folds[0]
        x, y = dev[settings["f2"]], dev["t1"].to_numpy()
        jobs = []
        for n in [500, 2000, None]:
            tr = f0["train"] if n is None else train_test_split(f0["train"], train_size=n, random_state=0,
                                                                  stratify=dev["t1"].to_numpy()[f0["train"]])[0]
            for m in ["lr", "rf", "xgb"]:
                jobs.append((dataset, M.Run("t1", "f2", m, "i0", "tuned", thresholds=False), x, y, tr, f0["val"]))
        rows += joblib.Parallel(n_jobs=len(jobs))(joblib.delayed(_time_job)(*j) for j in jobs)
        if M.tabpfn_available():        # one default TabPFN fit on the whole dev set (f1), predict test
            run = M.Run("t1", "f1", "tabpfn", "i0", "default", thresholds=False)
            xa = pd.concat([dev[settings["f1"]], test[settings["f1"]]], ignore_index=True)
            ya = np.concatenate([y, test["t1"].to_numpy()])
            rows.append(_time_job(dataset, run, xa, ya, np.arange(len(dev)), np.arange(len(dev), len(xa))))
        print(pd.DataFrame(rows).round(1).to_string())
    out = pd.DataFrame(rows).assign(analysis="post hoc")
    out.to_csv(OUT / "step0_timing.csv", index=False)
    return out


if __name__ == "__main__":
    environment()
    sanity()
    timing()
