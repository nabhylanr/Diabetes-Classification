"""Revision 2, Experiment 2 (post hoc): cross-dataset transfer with equal training size and case numbers.

Plan: results/14_revision2/analysis_plan.md (fixed before training). Five NHANES dev subsamples with exactly the
Shanghai dev class counts (3,020 NGR / 852 prediabetes / 239 DM), seeds 0 to 4; harmonised primary features (f1, f2)
and the Part D code (harmonised_data, shared_settings, train_predict as in fit_one); i0; 30 Optuna trials, seed 42.
Every fit is scored on both test sets. The Shanghai-trained models are the saved Part D fits.

    .venv/Scripts/python.exe notebooks/14_revision2_2_size_matched.py fit-cpu [n_jobs]
    .venv/Scripts/python.exe notebooks/14_revision2_2_size_matched.py fit-tabpfn
    .venv/Scripts/python.exe notebooks/14_revision2_2_size_matched.py analyze
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, revision as R

import joblib
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("part_d", ROOT / "notebooks" / "13_revision_D_cross_dataset.py")
PD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PD)

OUT = D.RESULTS / "14_revision2"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
CK = M.CHECKPOINTS / "revision2" / "size_matched"
SEEDS = [0, 1, 2, 3, 4]
SETTINGS = ["f1", "f2"]
TASKS = ["t1", "t2"]
COUNTS = {0: 3020, 1: 852, 2: 239}       # Shanghai dev class counts (checked against the data)


def subsample(y3, seed):
    """Row positions of an NHANES dev subsample with exactly COUNTS per class (without replacement, sorted)."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y3 == k), n, replace=False) for k, n in COUNTS.items()])
    return np.sort(idx)


def check_counts(data):
    sh = data["Shanghai"]["dev"][1]["t1"].value_counts().to_dict()
    if sh != COUNTS:
        raise ValueError(f"Shanghai dev class counts {sh} != {COUNTS}")


def fit_one(seed, setting, task, model, data):
    run = M.Run(task, setting, model, "i0", "tuned")
    path = CK / f"s{seed}" / f"{run.id}.joblib"
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = PD.shared_settings()[setting]
    xd, yd = data["NHANES"]["dev"]
    idx = subsample(yd["t1"].to_numpy(), seed)
    x, y = xd[cols].iloc[idx].reset_index(drop=True), yd[task].to_numpy()[idx]
    out = M.train_predict(run, x, y, data["NHANES"]["test"][0][cols], seed=42, n_trials=R.N_TRIALS)
    pipe = out.pop("pipeline")
    proba = {"NHANES": out.pop("proba"), "Shanghai": M.predict(pipe, task, data["Shanghai"]["test"][0][cols])}
    y3 = yd["t1"].to_numpy()[idx]
    out |= {"proba": proba, "run_id": run.id, "sub_seed": seed, "setting": setting, "train": "NHANES",
            "train_NO": yd["NO"].to_numpy()[idx], "class_counts": {k: int((y3 == k).sum()) for k in range(3)},
            "features_kept": list(pipe.named_steps["clean"].columns_)}
    tmp = path.with_suffix(".tmp")
    joblib.dump(out, tmp)
    tmp.replace(path)
    return str(path)


def jobs(kind):
    return [(s, st, t, m) for s in SEEDS for st in SETTINGS for t in TASKS for m in PD.MODELS_D
            if (m == "tabpfn") == (kind == "tabpfn")]


def fit(kind, n_jobs=12):
    data, _ = PD.harmonised_data()
    check_counts(data)
    todo = jobs(kind)
    print(f"experiment 2 {kind}: {len(todo)} fits", flush=True)
    if kind == "tabpfn":
        if not M.tabpfn_available():
            print("TabPFN not available")
            return
        for j in todo:
            print(j, flush=True)
            fit_one(*j, data)
    else:
        joblib.Parallel(n_jobs=n_jobs, verbose=5)(joblib.delayed(fit_one)(*j, data) for j in todo)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd == "fit-cpu":
        fit("cpu", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "fit-tabpfn":
        fit("tabpfn")
    elif cmd == "analyze":
        raise SystemExit("analyze is added after the fits")
