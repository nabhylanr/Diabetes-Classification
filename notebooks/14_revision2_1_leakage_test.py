"""Revision 2, Experiment 1 (post hoc): leakage effect on the held-out Shanghai test set.

Plan: results/14_revision2/analysis_plan.md (fixed before training). The final f2 models (final_params.csv: same
task, model and imbalance strategy) are refitted with label-derived columns added, tuned and fitted on the whole dev
set (30 Optuna trials, seed 42, R.fit_final), and the test set is predicted once. The clean f2 predictions are the
saved final ones (not refitted).

    .venv/Scripts/python.exe notebooks/14_revision2_1_leakage_test.py check
    .venv/Scripts/python.exe notebooks/14_revision2_1_leakage_test.py fit-cpu [n_jobs]
    .venv/Scripts/python.exe notebooks/14_revision2_1_leakage_test.py fit-tabpfn
    .venv/Scripts/python.exe notebooks/14_revision2_1_leakage_test.py kept
    .venv/Scripts/python.exe notebooks/14_revision2_1_leakage_test.py analyze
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

OUT = D.RESULTS / "14_revision2"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
CK = M.CHECKPOINTS / "revision2" / "leakage"
EXTRA = ["VAR00001", "ThalussemiaAND", "FPG", "PG2h"]
LEAK_SETS = {"thal": ["ThalussemiaAND"], "var": ["VAR00001"], "both": ["ThalussemiaAND", "VAR00001"],
             "glucose": ["FPG", "PG2h"]}
SET_LABEL = {"clean": "f2", "thal": "f2 + ThalussemiaAND", "var": "f2 + VAR00001", "both": "f2 + both",
             "glucose": "f2 + FPG + PG2h (upper reference)"}


def leaked_data():
    """(dev, test, settings, {"dev": extra, "test": extra}); extra columns merged from the raw file by NO, one to one,
    coded as in the leakage ablation of notebooks/02_preprocessing.ipynb (raw values, blanks stay missing)."""
    dev, test, settings, _ = D.load_dev_test()
    raw = D.load_raw()
    if not raw["NO"].is_unique:
        raise ValueError("NO is not unique in the raw file")
    raw = raw[["NO"] + EXTRA]
    extra = {}
    for name, d in [("dev", dev), ("test", test)]:
        m = d[["NO"]].merge(raw, on="NO", how="left", validate="one_to_one")
        if len(m) != len(d) or not (m["NO"].to_numpy() == d["NO"].to_numpy()).all() or m[EXTRA].isna().all(axis=1).any():
            raise ValueError(f"merge by NO is not one to one ({name})")
        extra[name] = m.drop(columns="NO")
    return dev, test, settings, extra


def final_runs():
    """The paper's final f2 runs (Shanghai), with their imbalance strategy."""
    ids = pd.read_csv(R.DATASETS["Shanghai"]["results"] / "final_params.csv")["run_id"]
    runs = []
    for rid in ids:
        t, f, m, i, tun = rid.split("__")
        if f == "f2" and m != "cdrs":
            runs.append(M.Run(t, "f2", m, i, tun))
    return runs


def check():
    dev, test, settings, extra = leaked_data()
    rows = []
    for split, d in [("dev", dev), ("test", test)]:
        e, y = extra[split], d["y3"]
        for c in ["VAR00001", "ThalussemiaAND"]:
            v = e[c]
            for val in sorted(v.dropna().unique()) + ["missing"]:
                mask = v.isna() if val == "missing" else (v == val)
                rows.append({"analysis": R.POST_HOC, "split": split, "column": c, "value": val, "n": int(mask.sum()),
                             "share": float(mask.mean()), "missing_share_column": float(v.isna().mean()),
                             **{f"n_{D.CLASS_NAMES[k]}": int((mask & (y == k)).sum()) for k in range(3)}})
        ab = y >= 1
        rows.append({"analysis": R.POST_HOC, "split": split, "column": "ThalussemiaAND", "value": "1 among abnormal glucose",
                     "n": int(((e["ThalussemiaAND"] == 1) & ab).sum()), "share": float((e["ThalussemiaAND"] == 1)[ab].mean())})
        rows.append({"analysis": R.POST_HOC, "split": split, "column": "MCV", "value": "< 80 fL",
                     "n": int((d["MCV"] < 80).sum()), "share": float((d["MCV"] < 80).mean())})
        fpg = e["FPG"] >= 6.1
        rows.append({"analysis": R.POST_HOC, "split": split, "column": "VAR00001", "value": "9 among FPG >= 6.1",
                     "n": int(((e["VAR00001"] == 9) & fpg).sum()), "share": float((e["VAR00001"] == 9)[fpg].mean())})
        rows.append({"analysis": R.POST_HOC, "split": split, "column": "VAR00001", "value": "9 with FPG < 6.1",
                     "n": int(((e["VAR00001"] == 9) & ~fpg).sum()), "share": np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e1_leak_check.csv", index=False)
    print(out.round(4).to_string())


def fit_one(run, sname, dev, test, settings, extra):
    cols = LEAK_SETS[sname]
    xd = pd.concat([dev[settings["f2"]], extra["dev"][cols]], axis=1)
    xt = pd.concat([test[settings["f2"]], extra["test"][cols]], axis=1)
    out = R.fit_final(run, dev, test, settings, CK, x_dev=xd, x_test=xt, tag=sname)
    return out["run_id"]


def fit(kind, n_jobs=12):
    dev, test, settings, extra = leaked_data()
    todo = [(r, s) for r in final_runs() for s in LEAK_SETS if (r.model == "tabpfn") == (kind == "tabpfn")]
    print(f"experiment 1 {kind}: {len(todo)} fits", flush=True)
    if kind == "tabpfn":
        if not M.tabpfn_available():
            print("TabPFN not available")
            return
        for r, s in todo:
            print(r.id, s, flush=True)
            fit_one(r, s, dev, test, settings, extra)
    else:
        joblib.Parallel(n_jobs=n_jobs, verbose=5)(
            joblib.delayed(fit_one)(r, s, dev, test, settings, extra) for r, s in todo)
    kept()


def load_fits():
    return {p.stem: joblib.load(p) for p in sorted(CK.glob("*.joblib"))}


def kept():
    """Did the Cleaner keep the added columns? (features_kept of every fit)"""
    rows = []
    for rid, f in load_fits().items():
        sname = rid.split("__")[-1]
        for c in LEAK_SETS[sname]:
            rows.append({"analysis": R.POST_HOC, "run_id": rid, "set": sname, "column": c,
                         "kept": c in f["features_kept"], "n_features_kept": len(f["features_kept"]),
                         "seconds": f["seconds"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e1_features_kept_check.csv", index=False)
    print(f"{out['run_id'].nunique()} fits; added columns dropped by the Cleaner: {int((~out['kept']).sum())}")
    if (~out["kept"]).any():
        print(out[~out["kept"]].to_string())
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "fit-cpu":
        fit("cpu", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "fit-tabpfn":
        fit("tabpfn")
    elif cmd == "kept":
        kept()
    elif cmd == "analyze":
        raise SystemExit("analyze is added after the fits")
