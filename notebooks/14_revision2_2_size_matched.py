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


# ---------------------------------------------------------------- analysis (plan, Experiment 2)
def _load(path):
    f = joblib.load(path)
    return f


def analyze(n_jobs=4):
    from src import revision2 as R2
    data, _ = PD.harmonised_data()
    check_counts(data)
    fits = {(s, st, t, m): _load(CK / f"s{s}" / f"{M.Run(t, st, m, 'i0', 'tuned').id}.joblib")
            for s in SEEDS for st in SETTINGS for t in TASKS for m in PD.MODELS_D}
    part_d = {(tr, st, t, m): _load(PD.CK_D / f"train_{tr.lower()}" / f"{M.Run(t, st, m, 'i0', 'tuned').id}.joblib")
              for tr in R.DATASETS for st in SETTINGS for t in TASKS for m in PD.MODELS_D}
    print(f"{len(fits)} size-matched fits, {len(part_d)} Part D fits")
    # training sets
    sh = data["Shanghai"]["dev"][1]["t1"].value_counts().sort_index()
    trows = [{"analysis": R.POST_HOC, "training_set": "Shanghai dev (Part D)", "seed": "", "n": int(sh.sum()),
              **{f"n_{D.CLASS_NAMES[k]}": int(sh[k]) for k in range(3)}}]
    nh = data["NHANES"]["dev"][1]["t1"].value_counts().sort_index()
    trows.append({"analysis": R.POST_HOC, "training_set": "NHANES dev, full (Part D)", "seed": "", "n": int(nh.sum()),
                  **{f"n_{D.CLASS_NAMES[k]}": int(nh[k]) for k in range(3)}})
    for s in SEEDS:
        cc = {f["class_counts"] == {k: v for k, v in COUNTS.items()} for key, f in fits.items() if key[0] == s}
        if cc != {True}:
            raise ValueError(f"class counts of seed {s} differ from the plan")
        trows.append({"analysis": R.POST_HOC, "training_set": "NHANES dev, size and case matched", "seed": s,
                      "n": sum(COUNTS.values()), **{f"n_{D.CLASS_NAMES[k]}": COUNTS[k] for k in range(3)}})
    rows, orig_rows, preds, params = [], [], [], []
    for te in R.DATASETS:
        for t in TASKS:
            y = data[te]["test"][1][t].to_numpy()
            idx = R2.resample_indices(t, y)
            vec = {}
            for st in SETTINGS:
                for m in PD.MODELS_D:
                    vec[(st, m, "shanghai")] = np.asarray(part_d[("Shanghai", st, t, m)]["proba"][te])
                    vec[(st, m, "nhanes_full")] = np.asarray(part_d[("NHANES", st, t, m)]["proba"][te])
                    for s in SEEDS:
                        vec[(st, m, f"s{s}")] = np.asarray(fits[(s, st, t, m)]["proba"][te])
            draws, point = R2.metric_draws(t, y, vec, idx, ["auroc"], n_jobs)
            dr = {k: v["auroc"].to_numpy() for k, v in draws.items()}
            pt = {k: v["auroc"] for k, v in point.items()}
            for st in SETTINGS:
                for m in PD.MODELS_D:
                    sh_k, full_k = (st, m, "shanghai"), (st, m, "nhanes_full")
                    sub = [(st, m, f"s{s}") for s in SEEDS]
                    if te == "Shanghai":       # external = NHANES-trained, internal = Shanghai-trained
                        dd = [dr[k] - dr[sh_k] for k in sub]
                        dp = [pt[k] - pt[sh_k] for k in sub]
                        ext_v, int_v = np.mean([pt[k] for k in sub]), pt[sh_k]
                        od, op = dr[full_k] - dr[sh_k], pt[full_k] - pt[sh_k]
                        o_ext, o_int = pt[full_k], pt[sh_k]
                    else:                      # external = Shanghai-trained, internal = NHANES-trained
                        dd = [dr[sh_k] - dr[k] for k in sub]
                        dp = [pt[sh_k] - pt[k] for k in sub]
                        ext_v, int_v = pt[sh_k], np.mean([pt[k] for k in sub])
                        od, op = dr[sh_k] - dr[full_k], pt[sh_k] - pt[full_k]
                        o_ext, o_int = pt[sh_k], pt[full_k]
                    sm = R2.summarize(np.mean(dp), np.mean(dd, axis=0))
                    rows.append({"analysis": R.POST_HOC, "test": te, "task": t, "setting": st, "model": m,
                                 "metric": "auroc", "external": ext_v, "internal": int_v, "diff": sm["estimate"],
                                 **{c: sm[c] for c in ["ci_low", "ci_high", "p", "n_boot_used"]},
                                 "sd_over_seeds": float(np.std(dp, ddof=1)),
                                 **{f"diff_s{s}": v for s, v in zip(SEEDS, dp)}})
                    so = R2.summarize(op, od)
                    orig_rows.append({"analysis": R.POST_HOC, "test": te, "task": t, "setting": st, "model": m,
                                      "metric": "auroc", "external": o_ext, "internal": o_int, "diff": so["estimate"],
                                      **{c: so[c] for c in ["ci_low", "ci_high", "p", "n_boot_used"]}})
            for (st, m, who), v in vec.items():
                if who in {f"s{s}" for s in SEEDS}:
                    f = fits[(int(who[1:]), st, t, m)]
                    preds.append(R.predictions_frame(f["run_id"], t, data[te]["test"][1]["NO"], y, v, f["rule_tuned"],
                                                     f["rule_default"]).assign(train=f"NHANES matched {who}", test=te))
    for key, f in fits.items():
        params.append({"analysis": R.POST_HOC, "seed": key[0], "setting": key[1], "task": key[2], "model": key[3],
                       "params": str(f["params"]), "rule_tuned": str(f["rule_tuned"]),
                       "n_features_kept": len(f["features_kept"]), "seconds": f["seconds"]})
    new = R.holm_by(pd.DataFrame(rows), ["test", "task", "setting"])
    orig = R.holm_by(pd.DataFrame(orig_rows), ["test", "task", "setting"])
    pub = pd.read_csv(PD.OUT / "d_drop_external_minus_internal.csv")
    pub = pub[(pub["metric"] == "auroc") & pub["setting"].isin(SETTINGS)][
        ["test", "task", "setting", "model", "diff", "ci_low", "ci_high", "p_holm"]]
    pub = pub.rename(columns={c: f"partd_published_{c}" for c in ["diff", "ci_low", "ci_high", "p_holm"]})
    o = orig[["test", "task", "setting", "model", "diff", "ci_low", "ci_high", "p_holm"]].rename(
        columns={c: f"partd_10k_{c}" for c in ["diff", "ci_low", "ci_high", "p_holm"]})
    side = new.merge(o, on=["test", "task", "setting", "model"]).merge(pub, on=["test", "task", "setting", "model"])
    counts = pd.DataFrame([{"analysis": R.POST_HOC, "version": v, "n_differences": len(d),
                            "holm_p_below_0.05": int((d[c] < 0.05).sum()),
                            "of_which_external_lower": int(((d[c] < 0.05) & (d[dcol] < 0)).sum())}
                           for v, d, c, dcol in [("Part D as published (7,714 NHANES, 1,000 resamples)", pub,
                                                  "partd_published_p_holm", "partd_published_diff"),
                                                 ("Part D recomputed (7,714 NHANES, 10,000 resamples)", orig, "p_holm", "diff"),
                                                 ("size and case matched (4,111 NHANES x 5 seeds, 10,000 resamples)",
                                                  new, "p_holm", "diff")]])
    pd.DataFrame(trows).to_csv(OUT / "e2_training_sets.csv", index=False)
    new.to_csv(OUT / "e2_external_minus_internal.csv", index=False)
    side.to_csv(OUT / "e2_vs_part_d.csv", index=False)
    counts.to_csv(OUT / "e2_significant_counts.csv", index=False)
    pd.concat(preds).to_csv(OUT / "e2_test_predictions.csv.gz", index=False)
    pd.DataFrame(params).to_csv(OUT / "e2_fits.csv", index=False)
    print(pd.DataFrame(trows).to_string())
    print(side.round(3).to_string())
    print(counts.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd == "fit-cpu":
        fit("cpu", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "fit-tabpfn":
        fit("tabpfn")
    elif cmd == "analyze":
        analyze(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
