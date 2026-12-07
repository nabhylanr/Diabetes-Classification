"""Chen (Rich Healthcare) as a scale experiment: hold-out at growing training sizes, up to the whole development block.

Why not the 5-fold x 3 protocol: a TabPFN run with all 147,290 development people costs about 26 days. Here every model
is trained once per size on the first n people of one fixed, label-stratified ordering of the development block and
scored on one fixed random sample of the locked test block (the test block is never used for fitting or choosing).
Sizes are nested, so the curve shows only what more training data does. The numbers are NOT comparable with the
cross-validated numbers of the other datasets, only the pattern is (does TabPFN keep its edge when data grows?).

TabPFN beyond 10,000 rows is an ensemble of partitions: the ordering is cut into consecutive blocks of CHUNK people
(stratified, since the ordering is), one TabPFN is fitted per block and the predicted probabilities are averaged. The
size-n ensemble uses the blocks that cover the first n people, so blocks are fitted once and shared between sizes.
This is "TabPFN (ensemble partisi)", not one model that sees everything. TabPFN keeps its default settings; LR, RF and
XGBoost use default settings and no resampling (i0) in `run`; `tune` adds tuned versions of the three, searched the
same way as in the other datasets (Optuna, N_TRIALS trials, inner 3-fold on the size-n training set only, log loss).

    python -m src.chen_scale run                 # resumable, results/10_chen_scale/
    python -m src.chen_scale tune                # resumable, after run
    python -m src.chen_scale summarize
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from . import chen as C
from . import data as D
from . import evaluation as ev
from . import modeling as M

OUT = D.RESULTS / "10_chen_scale"
SEED = 42
FEATURES = "f2"
CHUNK = 10_000
SIZES = [10_000, 20_000, 30_000, 50_000, 100_000, 147_290]
TEST_N = 20_000
BASELINES = ["lr", "rf", "xgb"]
N_TRIALS = 30
TASK = "t3"


def load_blocks():
    data = pd.read_csv(C.OUT_PATH)
    cols = json.loads(C.SETTINGS_PATH.read_text())[FEATURES]
    return data[data["split"] == "dev"].reset_index(drop=True), data[data["split"] == "test"].reset_index(drop=True), cols


def nested_order(y, seed=SEED):
    """Row order whose every prefix is label-stratified: rank inside the class (random) divided by class size."""
    rng = np.random.default_rng(seed)
    key = np.empty(len(y))
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        idx = rng.permutation(idx)
        key[idx] = (np.arange(len(idx)) + rng.random(len(idx))) / len(idx)
    return np.argsort(key, kind="stable")


def test_sample(y, n, seed=SEED):
    if n is None or n >= len(y):
        return np.arange(len(y))
    keep, _ = train_test_split(np.arange(len(y)), train_size=n, random_state=seed, stratify=y)
    return np.sort(keep)


def log(out, **kw):
    with open(out / "timings.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


def tune_job(m, n, xd, yd, xt, xt_full, out, n_trials):
    """Tune one baseline on the first n development people, refit on all n and predict both test sets."""
    f = out / "tuned" / f"{m}_n{n}.npz"
    if f.exists():
        return
    t0 = time.time()
    run_id = M.Run(TASK, FEATURES, m, "i0", "tuned")
    params, _, trials = M.tune(run_id, xd.iloc[:n], yd[:n], SEED, n_trials)
    pipe = M.make_pipeline(m, "i0", params, SEED)
    M.fit_pipeline(pipe, m, "i0", xd.iloc[:n], yd[:n])
    ps, pf = M.predict(pipe, TASK, xt), M.predict(pipe, TASK, xt_full)
    trials.to_csv(out / "tuned" / f"{m}_n{n}_trials.csv", index=False)
    (out / "tuned" / f"{m}_n{n}.json").write_text(json.dumps(
        {"params": params, "n_trials": n_trials, "seconds": round(time.time() - t0, 1)}))
    np.savez(f, sample=ps, full=pf)
    print(m, n, f"{time.time() - t0:.0f} s", params, flush=True)


def tune(out, jobs, n_trials):
    """Tuned LR, RF and XGBoost for every size of an existing `run` (same ordering and test sample)."""
    out = Path(out)
    (out / "tuned").mkdir(exist_ok=True)
    cfg = json.load(open(out / "config.json"))
    dev, test, cols = load_blocks()
    if cfg["dev_n"] < len(dev):                                 # tiny test mode
        dev = dev.iloc[nested_order(dev[TASK].to_numpy())[:cfg["dev_n"]]].reset_index(drop=True)
    dev = dev.iloc[nested_order(dev[TASK].to_numpy())].reset_index(drop=True)
    ts = test_sample(test[TASK].to_numpy(), cfg["test_n"])
    assert np.array_equal(test[TASK].to_numpy()[ts], np.load(out / "y_sample.npy"))
    xd, yd = dev[cols], dev[TASK].to_numpy()
    xt_full = test[cols]
    todo = [(m, n) for n in sorted(cfg["sizes"], reverse=True) for m in ["rf", "xgb", "lr"]]     # slowest first
    joblib.Parallel(n_jobs=jobs)(joblib.delayed(tune_job)(m, n, xd, yd, xt_full.iloc[ts], xt_full, out, n_trials)
                                 for m, n in todo)


def run(sizes, chunk, test_n, out, dev_n=None, single=None):
    out = Path(out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    (out / "baselines").mkdir(exist_ok=True)
    dev, test, cols = load_blocks()
    if dev_n is not None:                                       # tiny test mode only
        dev = dev.iloc[nested_order(dev[TASK].to_numpy())[:dev_n]].reset_index(drop=True)
    order = nested_order(dev[TASK].to_numpy())
    dev = dev.iloc[order].reset_index(drop=True)                # from here on a prefix of dev is the size-n training set
    xd, yd = dev[cols], dev[TASK].to_numpy()
    ts = test_sample(test[TASK].to_numpy(), test_n)
    xt_full, yt_full = test[cols], test[TASK].to_numpy()
    xt, yt = xt_full.iloc[ts], yt_full[ts]
    np.save(out / "y_sample.npy", yt)
    np.save(out / "y_full.npy", yt_full)
    json.dump({"sizes": sizes, "chunk": chunk, "test_n": len(ts), "dev_n": len(dev), "features": cols,
               "ifg_dev": float(yd.mean()), "ifg_test_sample": float(yt.mean()), "ifg_test_full": float(yt_full.mean())},
              open(out / "config.json", "w"), indent=1)

    # ---- baselines: one fit per (model, size), default settings
    for n in sizes:
        for m in BASELINES:
            f = out / "baselines" / f"{m}_n{n}.npz"
            if f.exists():
                continue
            t0 = time.time()
            pipe = M.make_pipeline(m, "i0", M.default_params(m), SEED)
            if m in ("rf", "xgb"):
                pipe.set_params(model__n_jobs=8)
            M.fit_pipeline(pipe, m, "i0", xd.iloc[:n], yd[:n])
            t1 = time.time()
            ps, pf = M.predict(pipe, TASK, xt), M.predict(pipe, TASK, xt_full)
            np.savez(f, sample=ps, full=pf)
            kept = list(pipe.named_steps["clean"].transform(xd.iloc[:5]).columns)
            log(out, kind="baseline", model=m, n=n, fit_s=round(t1 - t0, 1), predict_s=round(time.time() - t1, 1),
                auroc_sample=round(float(roc_auc_score(yt, ps)), 4),
                n_features=len(kept))

    # ---- tabpfn: partition ensemble, one block at a time (cleaner fitted once, label-free, on the development block)
    cleaner = D.Cleaner(impute=False).fit(xd)
    kept = list(cleaner.transform(xd.iloc[:5]).columns)
    log(out, kind="tabpfn_features", kept=kept)
    xt_c = cleaner.transform(xt)
    n_chunks = int(np.ceil(max(sizes) / chunk))
    for j in range(n_chunks):
        f = out / "chunks" / f"tabpfn_c{j}.npy"
        if f.exists():
            continue
        lo, hi = j * chunk, min((j + 1) * chunk, len(xd))
        t0 = time.time()
        model = M.make_model("tabpfn", "i0", {}, SEED + j)
        model.fit(cleaner.transform(xd.iloc[lo:hi]), yd[lo:hi])
        t1 = time.time()
        p = np.concatenate([model.predict_proba(xt_c.iloc[i:i + M.PREDICT_BATCH])[:, 1]
                            for i in range(0, len(xt_c), M.PREDICT_BATCH)])
        np.save(f, p)
        log(out, kind="tabpfn_chunk", chunk=j, rows=hi - lo, fit_s=round(t1 - t0, 1), predict_s=round(time.time() - t1, 1))

    # ---- optional: one TabPFN that sees `single` rows, to see what partitioning loses
    if single:
        f = out / "chunks" / f"tabpfn_single_n{single}.npy"
        if not f.exists():
            t0 = time.time()
            model = M.make_model("tabpfn", "i0", {}, SEED)
            model.fit(cleaner.transform(xd.iloc[:single]), yd[:single])
            t1 = time.time()
            p = np.concatenate([model.predict_proba(xt_c.iloc[i:i + M.PREDICT_BATCH])[:, 1]
                                for i in range(0, len(xt_c), M.PREDICT_BATCH)])
            np.save(f, p)
            log(out, kind="tabpfn_single", n=single, fit_s=round(t1 - t0, 1), predict_s=round(time.time() - t1, 1))


def boot(y, p, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        draws.append(ev.ranking_metrics(TASK, y[i], p[i]))
    d = pd.DataFrame(draws)
    return d.quantile(0.025), d.quantile(0.975)


def summarize(out):
    out = Path(out)
    cfg = json.load(open(out / "config.json"))
    chunk, ys, yf = cfg["chunk"], np.load(out / "y_sample.npy"), np.load(out / "y_full.npy")
    probs, rows, cmp = {}, [], []
    for n in cfg["sizes"]:
        for m in BASELINES:
            f = out / "baselines" / f"{m}_n{n}.npz"
            if f.exists():
                z = np.load(f)
                probs[(m, n)] = z["sample"]
                full = ev.ranking_metrics(TASK, yf, z["full"])
                rows.append({"model": m, "n_train": n, "test": "full", **full})
        for m in BASELINES:
            f = out / "tuned" / f"{m}_n{n}.npz"
            if f.exists():
                z = np.load(f)
                probs[(f"{m}_tuned", n)] = z["sample"]
                rows.append({"model": f"{m}_tuned", "n_train": n, "test": "full",
                             **ev.ranking_metrics(TASK, yf, z["full"])})
        need = range(int(np.ceil(n / chunk)))
        fs = [out / "chunks" / f"tabpfn_c{j}.npy" for j in need]
        if all(f.exists() for f in fs):
            probs[("tabpfn", n)] = np.mean([np.load(f) for f in fs], axis=0)
    single = {int(f.stem.split("_n")[-1]): np.load(f) for f in (out / "chunks").glob("tabpfn_single_n*.npy")}
    for k, p in single.items():
        probs[("tabpfn_single", k)] = p
    for (m, n), p in probs.items():
        lo, hi = boot(ys, p)
        pt = ev.ranking_metrics(TASK, ys, p)
        row = {"model": m, "n_train": n, "test": "sample", **pt}
        for k in ("auroc", "auprc", "brier", "log_loss"):
            row[f"{k}_lo"], row[f"{k}_hi"] = lo[k], hi[k]
        rows.append(row)
    for n in cfg["sizes"]:
        if ("tabpfn", n) in probs:
            for m in BASELINES + [f"{b}_tuned" for b in BASELINES]:
                if (m, n) in probs:
                    a1, a2, z, pv = ev.delong_test(ys, probs[("tabpfn", n)], probs[(m, n)])
                    cmp.append({"n_train": n, "vs": m, "auroc_tabpfn": a1, "auroc_other": a2, "diff": a1 - a2,
                                "z": z, "p": pv})
    for k in single:
        if ("tabpfn", k) in probs:
            a1, a2, z, pv = ev.delong_test(ys, probs[("tabpfn", k)], probs[("tabpfn_single", k)])
            cmp.append({"n_train": k, "vs": "tabpfn_single", "auroc_tabpfn": a1, "auroc_other": a2, "diff": a1 - a2,
                        "z": z, "p": pv})
    pd.DataFrame(rows).sort_values(["test", "model", "n_train"]).to_csv(out / "metrics.csv", index=False)
    cmp = pd.DataFrame(cmp)
    cmp["p_holm"] = cmp.groupby("vs")["p"].transform(lambda p: ev.holm(p.to_numpy()))   # over the sizes
    cmp.to_csv(out / "delong.csv", index=False)
    s = pd.DataFrame(rows)
    print(s[s["test"] == "sample"].pivot(index="n_train", columns="model", values="auroc").round(4).to_string())
    print(cmp.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tune", "summarize"])
    ap.add_argument("--jobs", type=int, default=6, help="tune: parallel (model, size) jobs")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--test-n", type=int, default=TEST_N)
    ap.add_argument("--dev-n", type=int, default=None, help="tiny test only")
    ap.add_argument("--single", type=int, default=None, help="also fit one TabPFN on this many rows")
    a = ap.parse_args()
    if a.cmd == "run":
        run([int(s) for s in a.sizes.split(",")], a.chunk, a.test_n, a.out, a.dev_n, a.single)
    elif a.cmd == "tune":
        tune(a.out, a.jobs, a.trials)
    else:
        summarize(a.out)
