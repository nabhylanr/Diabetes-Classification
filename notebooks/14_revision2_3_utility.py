"""Revision 2, Experiment 3 (post hoc, no training): practical value for choosing whom to test.

Plan: results/14_revision2/analysis_plan.md. Saved t2 f2 test predictions of both datasets plus CDRS.
1. fixed testing capacity (top 10 / 20 / 30%), ties at the cut-off by their expected value; model - CDRS sensitivity
   at 20% by paired bootstrap, Holm over the four models within each dataset;
2. decision curve (net benefit, threshold 2% to 20%), raw probabilities, CDRS left out;
3. one two-panel figure.
Bootstrap: 10,000 resamples, seed 0, the same indices for every score on a test set.

    .venv/Scripts/python.exe notebooks/14_revision2_3_utility.py analyze [n_jobs]
    .venv/Scripts/python.exe notebooks/14_revision2_3_utility.py independent-check
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, plots as P, revision as R, revision2 as R2

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = R2.OUT
(OUT / "figures").mkdir(parents=True, exist_ok=True)
MODELS = ["lr", "rf", "xgb", "tabpfn"]
CAPACITIES = [0.10, 0.20, 0.30]
THRESHOLDS = np.round(np.arange(0.02, 0.2001, 0.01), 2)
HIGHLIGHT = [0.05, 0.10]
CAP_METRICS = ["sensitivity", "precision", "tested_per_case", "cases_per_1000"]


def load_scores(ds):
    """(y, {model: score}) for the saved t2 f2 final models and CDRS, aligned on NO."""
    p = pd.read_csv(R.DATASETS[ds]["results"] / "test_predictions.csv.gz")
    p = p[p["run_id"].str.startswith("t2__f2__") | (p["run_id"] == "t2__cdrs__cdrs__i0__default")]
    w = p.pivot(index="NO", columns="run_id", values="p")
    y = p.groupby("NO")["y"].first().loc[w.index].to_numpy().astype(int)
    scores, run_ids = {}, {}
    for rid in w.columns:
        m = rid.split("__")[2]
        scores[m], run_ids[m] = w[rid].to_numpy(), rid
    if w.isna().any().any() or set(scores) != set(MODELS + ["cdrs"]):
        raise ValueError(f"{ds}: incomplete predictions {sorted(scores)}")
    return y, scores, run_ids


def _stats(y, scores):
    """Every per-resample statistic: capacity metrics for all scores, net benefit for the models and test-everyone."""
    out = {}
    for m, s in scores.items():
        for q in CAPACITIES:
            c = R2.capacity(y, s, q)
            for k in CAP_METRICS:
                out[("cap", m, q, k)] = c[k]
    for pt in THRESHOLDS:
        out[("nb", "all", pt, "nb")] = R2.net_benefit_all(y, pt)
        for m in MODELS:
            out[("nb", m, pt, "nb")] = R2.net_benefit(y, scores[m], pt)
    return out


def _chunk(y, scores, idx):
    return [_stats(y[i], {m: s[i] for m, s in scores.items()}) for i in idx]


def analyze(n_jobs=4):
    cap_rows, cmp_rows, nb_rows, info = [], [], [], []
    curves = {}
    for ds in R.DATASETS:
        y, scores, run_ids = load_scores(ds)
        idx = R2.resample_indices("t2", y)
        chunks = np.array_split(np.arange(len(idx)), n_jobs * 4)
        res = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_chunk)(y, scores, [idx[j] for j in c]) for c in chunks)
        draws = pd.DataFrame([r for part in res for r in part])
        point = pd.Series(_stats(y, scores))
        info.append({"analysis": R2.POST_HOC, "dataset": ds, "n": len(y), "dm_cases": int(y.sum()),
                     "prevalence": y.mean(), "n_boot_used": len(idx),
                     "cdrs_distinct_values": int(np.unique(scores["cdrs"]).size), **{f"run_{m}": r for m, r in run_ids.items()}})
        # 1. capacity
        for m in MODELS + ["cdrs"]:
            for q in CAPACITIES:
                for k in CAP_METRICS:
                    key = ("cap", m, q, k)
                    s = R2.summarize(point[key], draws[key])
                    cap_rows.append({"analysis": R2.POST_HOC, "dataset": ds, "model": m, "capacity": q,
                                     "people_flagged": R2.capacity(y, scores[m], q)["k"], "metric": k,
                                     **{c: s[c] for c in ["estimate", "ci_low", "ci_high", "n_boot_used"]}})
        for m in MODELS:
            a, b = ("cap", m, 0.2, "sensitivity"), ("cap", "cdrs", 0.2, "sensitivity")
            s = R2.summarize(point[a] - point[b], draws[a] - draws[b])
            cmp_rows.append({"analysis": R2.POST_HOC, "dataset": ds, "model": m, "capacity": 0.2,
                             "metric": "sensitivity", "model_value": point[a], "cdrs_value": point[b],
                             "diff": s["estimate"], "ci_low": s["ci_low"], "ci_high": s["ci_high"], "p": s["p"],
                             "n_boot_used": s["n_boot_used"]})
        # 2. decision curve
        for pt in THRESHOLDS:
            for m in MODELS + ["all"]:
                key = ("nb", m, pt, "nb")
                r = {"analysis": R2.POST_HOC, "dataset": ds, "strategy": m, "threshold": pt, "net_benefit": point[key]}
                if pt in HIGHLIGHT:
                    s = R2.summarize(point[key], draws[key])
                    r |= {"ci_low": s["ci_low"], "ci_high": s["ci_high"]}
                    if m != "all":
                        a = ("nb", "all", pt, "nb")
                        d = R2.summarize(point[key] - point[a], draws[key] - draws[a])
                        r |= {"minus_test_everyone": d["estimate"], "minus_all_ci_low": d["ci_low"],
                              "minus_all_ci_high": d["ci_high"]}
                nb_rows.append(r)
            nb_rows.append({"analysis": R2.POST_HOC, "dataset": ds, "strategy": "none", "threshold": pt,
                            "net_benefit": 0.0})
        curves[ds] = pd.DataFrame([r for r in nb_rows if r["dataset"] == ds])
    cap = pd.DataFrame(cap_rows)
    cmp = R.holm_by(pd.DataFrame(cmp_rows), ["dataset"])
    nb = pd.DataFrame(nb_rows)
    pd.DataFrame(info).to_csv(OUT / "e3_test_sets.csv", index=False)
    cap.to_csv(OUT / "e3_capacity.csv", index=False)
    cmp.to_csv(OUT / "e3_capacity_minus_cdrs.csv", index=False)
    nb.to_csv(OUT / "e3_decision_curve.csv", index=False)
    figure(curves)
    print(pd.DataFrame(info).to_string())
    show = cap.assign(cell=cap.apply(lambda r: f"{r.estimate:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})", axis=1))
    print(show.pivot_table(index=["dataset", "capacity", "model"], columns="metric", values="cell",
                           aggfunc="first").to_string())
    print(cmp.round(4).to_string())
    print(nb[nb["threshold"].isin(HIGHLIGHT)].round(4).to_string())


def figure(curves):
    P.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=False)
    for ax, (ds, c) in zip(axes, curves.items()):
        for m in MODELS:
            d = c[c["strategy"] == m]
            ax.plot(100 * d["threshold"], d["net_benefit"], color=P.MODEL_COLORS[m], lw=1.6, label=M.MODEL_NAMES[m])
        d = c[c["strategy"] == "all"]
        ax.plot(100 * d["threshold"], d["net_benefit"], color=P.MUTED, lw=1.2, ls="--", label="Test everyone")
        ax.axhline(0, color=P.INK, lw=0.9, label="Test nobody")
        for h in HIGHLIGHT:
            ax.axvline(100 * h, color=P.GRID, lw=3, zorder=0)
        top = c.loc[c["strategy"] != "none", "net_benefit"].max()
        ax.set_ylim(-0.25 * top, 1.15 * top)
        ax.set_xlim(2, 20)
        ax.set_xticks([2, 5, 10, 15, 20])
        ax.set_xlabel("threshold probability (%)")
        ax.set_title(ds)
    axes[0].set_ylabel("net benefit")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    R.save_fig(fig, OUT / "figures" / "e3_decision_curve")
    plt.close(fig)


# ---------------------------------------------------------------- independent check (no src/evaluation.py)
def independent_check():
    """Headline numbers recomputed with scikit-learn / numpy from the saved prediction files only."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rs = ROOT / "results"
    sh_final = pd.read_csv(rs / "08_final_evaluation" / "test_predictions.csv.gz")
    nh_final = pd.read_csv(rs / "09_nhanes" / "08_final_evaluation" / "test_predictions.csv.gz")
    e1 = pd.read_csv(OUT / "e1_test_predictions.csv.gz")
    e2 = pd.read_csv(OUT / "e2_test_predictions.csv.gz")
    cross = pd.read_csv(rs / "13_revision" / "D_cross_dataset" / "test_predictions_cross.csv.gz")
    d1 = pd.read_csv(OUT / "e1_leaked_minus_clean.csv")
    d2 = pd.read_csv(OUT / "e2_external_minus_internal.csv")
    cap = pd.read_csv(OUT / "e3_capacity.csv")
    nb = pd.read_csv(OUT / "e3_decision_curve.csv")
    sfa = pd.read_csv(OUT / "e1_single_feature_auroc.csv")
    P3 = ["p_ngr", "p_pre", "p_dm"]

    def run(df, rid, **kw):
        g = df[df["run_id"] == rid]
        for k, v in kw.items():
            g = g[g[k] == v]
        return g.sort_values("NO")

    def macro(g):
        return roc_auc_score(g["y"], g[P3].to_numpy(), multi_class="ovr", average="macro")

    rows = []

    def add(q, mine, reported, where):
        rows.append({"analysis": R.POST_HOC, "quantity": q, "recomputed_sklearn": mine, "reported": reported,
                     "abs_diff": abs(mine - reported), "reported_in": where})

    def rep1(task, st, m, metric, col):
        r = d1[(d1.task == task) & (d1.set == st) & (d1.model == m) & (d1.metric == metric)]
        return float(r[col].iloc[0])

    # experiment 1
    clean_lr = run(sh_final, "t1__f2__lr__i0__tuned")
    add("E1 t1 clean LR macro AUROC", macro(clean_lr), rep1("t1", "var", "lr", "auroc", "clean"), "e1_leaked_minus_clean.csv")
    for st, m, rid_m in [("var", "lr", "lr__i0"), ("thal", "tabpfn", "tabpfn__i0"), ("both", "xgb", "xgb__i0")]:
        g = run(e1, f"t1__f2__{rid_m}__tuned__{st}")
        c = run(sh_final, f"t1__f2__{rid_m}__tuned")
        add(f"E1 t1 {st} {m}: leaked - clean macro AUROC", macro(g) - macro(c), rep1("t1", st, m, "auroc", "diff"),
            "e1_leaked_minus_clean.csv")
    g, c = run(e1, "t1__f2__rf__i1__tuned__thal"), run(sh_final, "t1__f2__rf__i1__tuned")
    add("E1 t1 thal RF: leaked - clean DM AUPRC", average_precision_score(g["y"] == 2, g["p_dm"])
        - average_precision_score(c["y"] == 2, c["p_dm"]), rep1("t1", "thal", "rf", "auprc_dm", "diff"),
        "e1_leaked_minus_clean.csv")
    g, c = run(e1, "t2__f2__xgb__i1__tuned__var"), run(sh_final, "t2__f2__xgb__i1__tuned")
    add("E1 t2 var XGBoost: leaked - clean AUROC", roc_auc_score(g["y"], g["p"]) - roc_auc_score(c["y"], c["p"]),
        rep1("t2", "var", "xgb", "auroc", "diff"), "e1_leaked_minus_clean.csv")
    # single-feature audit (dev set, raw file)
    raw = pd.read_csv(ROOT / "data" / "Dataset for diabetes research.csv", encoding="gbk", dtype=str)
    raw = raw.replace(r"^\s*$", np.nan, regex=True)
    ds = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    dv = ds[ds["split"] == "dev"][["NO", "y3"]].merge(
        raw[["NO", "VAR00001"]].assign(NO=lambda x: x["NO"].astype(int)), on="NO", validate="one_to_one")
    v = pd.to_numeric(dv["VAR00001"]).fillna(pd.to_numeric(dv["VAR00001"]).median())
    a = roc_auc_score(dv["y3"] >= 1, v)
    add("E1 dev single-feature AUROC VAR00001, abnormal vs NGR", max(a, 1 - a),
        float(sfa.loc[sfa.column == "VAR00001", "auroc_t3_abnormal"].iloc[0]), "e1_single_feature_auroc.csv")
    # experiment 2
    for te, t, st, m in [("Shanghai", "t1", "f2", "lr"), ("NHANES", "t2", "f2", "tabpfn")]:
        rid = f"{t}__{st}__{m}__i0__tuned"
        sh_model = run(cross, rid, train="Shanghai", test=te)
        f = roc_auc_score if t == "t2" else None
        score = (lambda g: roc_auc_score(g["y"], g["p"])) if t == "t2" else macro
        subs = [score(run(e2, rid, train=f"NHANES matched s{s}", test=te)) for s in range(5)]
        diff = np.mean(subs) - score(sh_model) if te == "Shanghai" else score(sh_model) - np.mean(subs)
        r = d2[(d2.test == te) & (d2.task == t) & (d2.setting == st) & (d2.model == m)]
        add(f"E2 {te} test {t} {st} {m}: external - internal AUROC (mean of 5 seeds)", diff, float(r["diff"].iloc[0]),
            "e2_external_minus_internal.csv")
    # experiment 3
    for ds_name, df, rid, m in [("NHANES", nh_final, "t2__f2__lr__i0__tuned", "lr"),
                                ("Shanghai", sh_final, "t2__f2__tabpfn__i0__tuned", "tabpfn")]:
        g = run(df, rid)
        k = int(np.floor(0.2 * len(g) + 0.5))
        top = g.sort_values("p", ascending=False).head(k)
        mine = top["y"].sum() / g["y"].sum()
        rep = cap[(cap.dataset == ds_name) & (cap.model == m) & (cap.capacity == 0.2) & (cap.metric == "sensitivity")]
        add(f"E3 {ds_name} {m}: sensitivity at 20% capacity", mine, float(rep["estimate"].iloc[0]), "e3_capacity.csv")
    g = run(sh_final, "t2__cdrs__cdrs__i0__default")
    k = int(np.floor(0.2 * len(g) + 0.5))
    rng = np.random.default_rng(1)
    sims = [g.assign(u=rng.random(len(g))).sort_values(["p", "u"], ascending=False).head(k)["y"].sum()
            for _ in range(20000)]
    rep = cap[(cap.dataset == "Shanghai") & (cap.model == "cdrs") & (cap.capacity == 0.2) & (cap.metric == "sensitivity")]
    add("E3 Shanghai CDRS: sensitivity at 20% (random tie-breaking, 20,000 simulations)", np.mean(sims) / g["y"].sum(),
        float(rep["estimate"].iloc[0]), "e3_capacity.csv")
    for ds_name, df, rid, m, pt in [("Shanghai", sh_final, "t2__f2__tabpfn__i0__tuned", "tabpfn", 0.05),
                                    ("NHANES", nh_final, "t2__f2__xgb__i0__tuned", "xgb", 0.10)]:
        g = run(df, rid)
        t = g["p"] >= pt
        mine = ((t & (g["y"] == 1)).sum() - (t & (g["y"] == 0)).sum() * pt / (1 - pt)) / len(g)
        rep = nb[(nb.dataset == ds_name) & (nb.strategy == m) & np.isclose(nb.threshold, pt)]
        add(f"E3 {ds_name} {m}: net benefit at {pt:.0%}", mine, float(rep["net_benefit"].iloc[0]), "e3_decision_curve.csv")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "independent_check.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd == "analyze":
        analyze(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "independent-check":
        independent_check()
