"""Part D additions (post hoc), from the saved Part D predictions only; no new training.

1. External models, primary set: paired bootstrap of LR - TabPFN AUROC in all 8 cells (test set x features x task),
   Holm over the 8 cells.
2. t2 internal and external models - CDRS on the same test set: DeLong AUROC (primary) and a 20,000-resample paired
   bootstrap (check), Holm over all 32 comparisons for each.
Bootstrap p values are (count + 1) / (B + 1), never 0 (src/revision.py bootstrap_p).
3. Independent check: 10 key numbers recomputed with scikit-learn directly from the saved probabilities, without
   src/evaluation.py, next to the reported values.
    .venv/Scripts/python.exe notebooks/13_revision_D2_comparisons.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import src.evaluation as E
import src.revision as R

D = R.OUT / "D_cross_dataset"
OTHER = {"Shanghai": "NHANES", "NHANES": "Shanghai"}
MODELS = ["lr", "rf", "xgb", "tabpfn"]
PCOLS = ["p_ngr", "p_pre", "p_dm"]


def preds():
    return pd.read_csv(D / "test_predictions_cross.csv.gz")


def get(pr, train, test, setting, task, model):
    g = pr[(pr["train"] == train) & (pr["test"] == test) & (pr["run_id"] == f"{task}__{setting}__{model}__i0__tuned")]
    assert len(g), (train, test, setting, task, model)
    p = g[PCOLS].to_numpy() if task == "t1" else g["p"].to_numpy()
    return g["NO"].to_numpy(), g["y"].to_numpy().astype(int), p


def cdrs(test):
    """CDRS test probabilities from the paper's saved final checkpoint (read only); same people and order as the
    Part D predictions (checked by id below)."""
    return np.asarray(R.saved_final(test)["t2__cdrs__cdrs__i0__default"]["proba"])


def lr_minus_tabpfn(pr):
    rows = []
    for te in R.DATASETS:
        for st in ["f1", "f2"]:
            for t in ["t1", "t2"]:
                ids, y, p_lr = get(pr, OTHER[te], te, st, t, "lr")
                ids2, y2, p_tab = get(pr, OTHER[te], te, st, t, "tabpfn")
                assert np.array_equal(ids, ids2)
                rows.append({"analysis": R.POST_HOC, "test": te, "trained_on": OTHER[te], "setting": st, "task": t,
                             "comparison": "LR - TabPFN, external", "metric": "auroc",
                             **R.bootstrap_diff(t, y, p_lr, p_tab, "auroc", n_boot=R.N_BOOT)})
    out = pd.DataFrame(rows)
    out["family"] = "all 8 cells"
    out = R.holm_by(out, ["family"])
    out["supports_lr_transfers_better"] = (out["p_holm"] < 0.05) & (out["diff"] > 0)
    out.to_csv(D / "d2_lr_minus_tabpfn_external.csv", index=False)
    return out


N_BOOT_CDRS = 20000


def _vs_cdrs(y, p, pc):
    """DeLong (primary: diff, normal 95% ci, p) and a 20,000-resample paired bootstrap of AUROC as a check."""
    dl = R.delong_ci(y, p, pc)
    bs = R.paired_bootstrap("t2", y, p, pc, roc_auc_score, n_boot=N_BOOT_CDRS)
    assert abs(bs["diff"] - dl["diff"]) < 1e-12
    return {"auroc_model": dl["auroc_a"], "auroc_cdrs": dl["auroc_b"], "diff": dl["diff"], "ci_low": dl["ci_low"],
            "ci_high": dl["ci_high"], "z": dl["z"], "p": dl["p"], "boot_ci_low": bs["ci_low"],
            "boot_ci_high": bs["ci_high"], "boot_p": bs["p"], "boot_n_used": bs["n_boot_used"]}


def minus_cdrs(pr):
    """Model - CDRS AUROC, t2. 1,000 resamples cannot give a p below 1/1001, too coarse for Holm over 32 tests, so
    DeLong is the primary test and a 20,000-resample bootstrap the check; Holm over all 32 for each."""
    keys, jobs = [], []
    for te in R.DATASETS:
        pc = cdrs(te)
        for tr in [te, OTHER[te]]:
            for st in ["f1", "f2"]:
                for m in MODELS:
                    ids, y, p = get(pr, tr, te, st, "t2", m)
                    assert len(pc) == len(y)
                    keys.append({"analysis": R.POST_HOC, "test": te, "trained_on": tr,
                                 "direction": "internal" if tr == te else "external", "setting": st, "model": m,
                                 "comparison": "model - CDRS", "metric": "auroc"})
                    jobs.append((y, p, pc))
    res = joblib.Parallel(n_jobs=-1)(joblib.delayed(_vs_cdrs)(*j) for j in jobs)
    out = pd.DataFrame([k | {"method": "DeLong (primary)"} | r for k, r in zip(keys, res)])
    out["family"] = "all 32 comparisons"
    out = R.holm_by(out, ["family"])
    out = R.holm_by(out, ["family"], col="boot_p", out="boot_p_holm")
    out.to_csv(D / "d2_minus_cdrs.csv", index=False)
    return out


def sizes():
    rows = []
    for ds in R.DATASETS:
        dev, test, _, _ = R.load(ds)
        for split, df in [("dev (training)", dev), ("test", test)]:
            rows.append({"analysis": R.POST_HOC, "dataset": ds, "split": split, "n": len(df),
                         "ngr": int((df["t1"] == 0).sum()), "prediabetes": int((df["t1"] == 1).sum()),
                         "dm": int((df["t1"] == 2).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(D / "d2_sample_sizes.csv", index=False)
    return out


def independent_check(pr):
    """sklearn only, from the saved probabilities; reported values from the Part D CSV tables."""
    long = pd.read_csv(D / "d_metrics_long.csv")
    drop = pd.read_csv(D / "d_drop_external_minus_internal.csv")

    def rep(te, st, t, m, direction, metric):
        r = long[(long["test"] == te) & (long["setting"] == st) & (long["task"] == t) & (long["model"] == m)
                 & (long["direction"] == direction) & (long["metric"] == metric)]
        return float(r["estimate"].iloc[0])

    def auroc(t, y, p):
        return roc_auc_score(y, p, multi_class="ovr", average="macro") if t == "t1" else roc_auc_score(y, p)

    def tr(te, direction):
        return te if direction == "internal" else OTHER[te]

    rows = []

    def add(label, recomputed, reported, source):
        rows.append({"analysis": R.POST_HOC, "quantity": label, "recomputed_sklearn": recomputed,
                     "reported": reported, "abs_difference": abs(recomputed - reported), "reported_in": source})

    for te, st, t, m, direction in [("NHANES", "f2", "t1", "tabpfn", "internal"), ("NHANES", "f2", "t1", "tabpfn", "external"),
                                    ("NHANES", "f2", "t1", "lr", "external"), ("Shanghai", "f2", "t2", "rf", "external"),
                                    ("Shanghai", "f2", "t2", "tabpfn", "internal")]:
        _, y, p = get(pr, tr(te, direction), te, st, t, m)
        add(f"{te} test, {st} {t} {R_NAMES[m]} {direction}: AUROC", auroc(t, y, p), rep(te, st, t, m, direction, "auroc"),
            "d_metrics_long.csv")
    for te in R.DATASETS:
        _, y, _ = get(pr, te, te, "f2", "t2", "lr")
        add(f"{te} test: CDRS AUROC", roc_auc_score(y, cdrs(te)), rep(te, "cdrs", "t2", "cdrs", "reference", "auroc"),
            "d_metrics_long.csv")
    _, y, p = get(pr, "NHANES", "NHANES", "f2", "t1", "tabpfn")
    add("NHANES test, f2 t1 TabPFN internal: DM AUPRC", average_precision_score(y == 2, p[:, 2]),
        rep("NHANES", "f2", "t1", "tabpfn", "internal", "auprc_dm"), "d_metrics_long.csv")
    _, y, p = get(pr, "Shanghai", "Shanghai", "f2", "t2", "lr")
    add("Shanghai test, f2 t2 LR internal: Brier", brier_score_loss(y, p),
        rep("Shanghai", "f2", "t2", "lr", "internal", "brier"), "d_metrics_long.csv")
    _, y, pe = get(pr, "Shanghai", "NHANES", "f1", "t1", "rf")
    _, _, pi = get(pr, "NHANES", "NHANES", "f1", "t1", "rf")
    r = drop[(drop["test"] == "NHANES") & (drop["setting"] == "f1") & (drop["task"] == "t1") & (drop["model"] == "rf")
             & (drop["metric"] == "auroc")]
    add("NHANES test, f1 t1 RF: external - internal AUROC", auroc("t1", y, pe) - auroc("t1", y, pi),
        float(r["diff"].iloc[0]), "d_drop_external_minus_internal.csv")
    out = pd.DataFrame(rows)
    out.to_csv(D / "d2_independent_check.csv", index=False)
    return out


R_NAMES = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "tabpfn": "TabPFN"}

if __name__ == "__main__":
    pr = preds()
    # CDRS probabilities and the Part D predictions must list the same people in the same order
    for te in R.DATASETS:
        _, test, _, _ = R.load(te)
        ids, _, _ = get(pr, te, te, "f2", "t2", "lr")
        assert np.array_equal(ids, test["NO" if "NO" in test else "SEQN"].to_numpy())
    pd.set_option("display.width", 250)
    print(lr_minus_tabpfn(pr).to_string())
    print(minus_cdrs(pr).to_string())
    print(sizes().to_string())
    print(independent_check(pr).to_string())
