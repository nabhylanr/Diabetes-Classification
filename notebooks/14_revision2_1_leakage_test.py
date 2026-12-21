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


# ---------------------------------------------------------------- analysis (plan, Experiment 1)
MODELS = ["lr", "rf", "xgb", "tabpfn"]
T_METRICS = {"t1": ["auroc", "auroc_dm", "auroc_pre", "auprc_dm"], "t2": ["auroc", "auprc"]}
PRIMARY = ["thal", "var"]


def clean_predictions(test):
    """Saved final f2 test probabilities in test order, checked against the final checkpoints."""
    p = pd.read_csv(R.DATASETS["Shanghai"]["results"] / "test_predictions.csv.gz")
    ck = R.saved_final("Shanghai")
    out = {}
    for r in final_runs():
        g = p[p["run_id"] == r.id].set_index("NO").loc[test["NO"]]
        v = g[["p_ngr", "p_pre", "p_dm"]].to_numpy() if r.task == "t1" else g["p"].to_numpy()
        if r.id in ck and np.abs(np.asarray(ck[r.id]["proba"]) - v).max() > 1e-9:
            raise ValueError(f"saved predictions differ from the checkpoint: {r.id}")
        out[r.id] = v
    return out


def audit_auc(score, y):
    """Single-feature AUROC as in the audit of notebooks/01_eda.ipynb (cell 16): max(a, 1 - a)."""
    from sklearn.metrics import roc_auc_score
    if score.nunique() < 2:
        return np.nan
    a = roc_auc_score(y, score)
    return max(a, 1 - a)


def analyze(n_jobs=4):
    from src import revision2 as R2
    dev, test, settings, extra = leaked_data()
    fits = load_fits()
    print(f"{len(fits)} fits found (expected 32)")
    k = kept()
    if (~k["kept"]).any():
        raise SystemExit("the Cleaner dropped an added column: report it and ask before analysing that set (plan)")
    clean = clean_predictions(test)
    diff_rows, claim_rows, rank_rows, preds, params = [], [], [], [], []
    for task in ["t1", "t2"]:
        y = test[task].to_numpy()
        runs = {r.model: r for r in final_runs() if r.task == task}
        vectors = {("clean", m): clean[runs[m].id] for m in MODELS}
        for s in LEAK_SETS:
            for m in MODELS:
                vectors[(s, m)] = np.asarray(fits[f"{runs[m].id}__{s}"]["proba"])
        idx = R2.resample_indices(task, y)
        draws, point = R2.metric_draws(task, y, vectors, idx, T_METRICS[task], n_jobs)
        # 1. leaked - clean per model
        for s in LEAK_SETS:
            for m in MODELS:
                for metric in T_METRICS[task]:
                    d = R2.summarize(point[(s, m)][metric] - point[("clean", m)][metric],
                                     draws[(s, m)][metric] - draws[("clean", m)][metric])
                    diff_rows.append({"analysis": R.POST_HOC, "task": task, "set": s, "set_label": SET_LABEL[s],
                                      "role": "upper reference" if s == "glucose" else "leaked column",
                                      "model": m, "run_id": f"{runs[m].id}__{s}", "metric": metric,
                                      "clean": point[("clean", m)][metric], "leaked": point[(s, m)][metric],
                                      "diff": d["estimate"], **{c: d[c] for c in ["ci_low", "ci_high", "p", "n_boot_used"]}})
        # 3. ranking (point estimates) and share of resamples in which each model is first
        for s in ["clean"] + list(LEAK_SETS):
            pts = pd.Series({m: point[(s, m)]["auroc"] for m in MODELS})
            mat = np.column_stack([draws[(s, m)]["auroc"].to_numpy() for m in MODELS])
            first = np.bincount(mat.argmax(1), minlength=len(MODELS)) / len(mat)
            for j, m in enumerate(MODELS):
                rank_rows.append({"analysis": R.POST_HOC, "task": task, "set": s, "set_label": SET_LABEL.get(s, s),
                                  "metric": "auroc", "model": m, "auroc": pts[m],
                                  "rank": int(pts.rank(ascending=False, method="min")[m]), "share_resamples_first": first[j]})
        # 2. direct test of the main claim (t1 macro AUROC)
        if task == "t1":
            clean_mat = np.column_stack([draws[("clean", m)]["auroc"].to_numpy() for m in MODELS])
            spread_d = clean_mat.max(1) - clean_mat.min(1)
            cp = np.array([point[("clean", m)]["auroc"] for m in MODELS])
            spread_p = cp.max() - cp.min()
            sp = R2.summarize(spread_p, spread_d)
            claim_rows.append({"analysis": R.POST_HOC, "column_set": "clean models", "statistic": "b: spread (max - min)",
                               **{c: sp[c] for c in ["estimate", "ci_low", "ci_high", "n_boot_used"]}})
            for c in ["thal", "var", "both"]:
                gain_d = np.mean([draws[(c, m)]["auroc"].to_numpy() - draws[("clean", m)]["auroc"].to_numpy()
                                  for m in MODELS], axis=0)
                gain_p = np.mean([point[(c, m)]["auroc"] - point[("clean", m)]["auroc"] for m in MODELS])
                a = R2.summarize(gain_p, gain_d)
                d = R2.summarize(gain_p - spread_p, gain_d - spread_d)
                role = "primary" if c in PRIMARY else "secondary"
                claim_rows.append({"analysis": R.POST_HOC, "column_set": SET_LABEL[c], "role": role,
                                   "statistic": "a: mean leakage gain over 4 models", **a})
                claim_rows.append({"analysis": R.POST_HOC, "column_set": SET_LABEL[c], "role": role,
                                   "statistic": "a - b", **d})
        for s in LEAK_SETS:
            for m in MODELS:
                rid = f"{runs[m].id}__{s}"
                f = fits[rid]
                preds.append(R.predictions_frame(rid, task, test["NO"], y, np.asarray(f["proba"]), f["rule_tuned"],
                                                 f["rule_default"]))
                params.append({"analysis": R.POST_HOC, "run_id": rid, "params": str(f["params"]),
                               "rule_tuned": str(f["rule_tuned"]), "n_features_kept": len(f["features_kept"]),
                               "features_kept": ";".join(f["features_kept"]), "seconds": f["seconds"]})
    diff = R.holm_by(pd.DataFrame(diff_rows), ["task", "set", "metric"])
    claim = pd.DataFrame(claim_rows)
    prim = (claim["statistic"] == "a - b") & (claim["role"] == "primary")
    claim["p_holm"] = np.nan
    claim.loc[prim, "p_holm"] = E.holm(claim.loc[prim, "p"].to_numpy())
    claim["note"] = np.where(claim["statistic"].str.startswith("b"),
                             "max - min of four noisy AUROCs is biased upwards under resampling: the test of a - b > 0 "
                             "is conservative", "")
    # 4. single-feature AUROC on the development set (audit rule, threshold 0.75)
    audit = []
    for c in EXTRA:
        v = extra["dev"][c]
        filled = v.fillna(v.median())
        r = {"analysis": R.POST_HOC, "column": c, "role": "upper reference" if c in ["FPG", "PG2h"] else "leaked column",
             "missing_%": 100 * v.isna().mean(), "auroc_t2_dm": audit_auc(filled, dev["t2"]),
             "auroc_t3_abnormal": audit_auc(filled, (dev["y3"] >= 1).astype(int))}
        r["flagged_by_0.75_rule"] = bool(max(r["auroc_t2_dm"], r["auroc_t3_abnormal"]) > 0.75)
        audit.append(r)
    audit = pd.DataFrame(audit)
    diff.to_csv(OUT / "e1_leaked_minus_clean.csv", index=False)
    claim.to_csv(OUT / "e1_main_claim.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "e1_ranking.csv", index=False)
    audit.to_csv(OUT / "e1_single_feature_auroc.csv", index=False)
    pd.concat(preds).to_csv(OUT / "e1_test_predictions.csv.gz", index=False)
    pd.DataFrame(params).to_csv(OUT / "e1_fits.csv", index=False)
    show = diff.assign(cell=diff.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}) "
                                                 f"p_holm {R.fmt_p(r.p_holm)}", axis=1))
    print(show.pivot_table(index=["task", "metric", "set"], columns="model", values="cell", aggfunc="first").to_string())
    print(claim.round(4).to_string())
    print(pd.DataFrame(rank_rows).round(3).to_string())
    print(audit.round(3).to_string())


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
        analyze(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
