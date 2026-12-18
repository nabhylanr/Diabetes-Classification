"""Helpers for the post hoc revision experiments (notebooks/13_revision_*.py).

Reuses modeling.py and evaluation.py; only adds what they do not have: dataset loaders with fixed paths, the final-fit
wrapper of notebooks 08/09 with a new checkpoint folder, metrics missing from `evaluation.ranking_metrics`, and
calibration slope / intercept. Every table written with these helpers carries analysis = "post hoc".
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from . import data as D, evaluation as E, modeling as M, nhanes as N

OUT = D.RESULTS / "13_revision"
CKPT = M.CHECKPOINTS / "revision"
N_TRIALS = 30
N_BOOT = 1000
POST_HOC = "post hoc"

DATASETS = {
    "Shanghai": {"results": D.RESULTS / "08_final_evaluation", "ckpt": M.CHECKPOINTS / "final",
                 "cv": D.PROCESSED / "cv_folds.csv"},
    "NHANES": {"results": D.RESULTS / "09_nhanes" / "08_final_evaluation", "ckpt": M.CHECKPOINTS / "nhanes" / "final",
               "cv": D.RESULTS / "09_nhanes" / "cv_folds.csv"},
}


def load(dataset):
    """(dev, test, settings, folds) exactly as notebooks 08 (Shanghai) and 09 (NHANES) use them."""
    if dataset == "Shanghai":
        return D.load_dev_test()
    dev, settings = N.load("dev")
    test, _ = N.load("test")
    folds = D.fold_indices(pd.read_csv(DATASETS["NHANES"]["cv"]), len(dev))
    return dev, test, settings, folds


def out_dir(name):
    d = OUT / name
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def saved_final(dataset):
    """{run_id: checkpoint dict} of the paper's final models (read only)."""
    return {p.stem: joblib.load(p) for p in sorted(DATASETS[dataset]["ckpt"].glob("*.joblib"))}


def fit_final(run, dev, test, settings, ckpt_dir, seed=42, n_trials=N_TRIALS, x_dev=None, x_test=None, tag=None):
    """Same as fit_final in notebooks 08 / 09: train_predict on the whole dev set, predict test, checkpoint.

    x_dev / x_test replace dev[cols] / test[cols] (used by the daily lab correction). tag makes a distinct file name.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rid = run.id if tag is None else f"{run.id}__{tag}"
    path = ckpt_dir / f"{rid}.joblib"
    if path.exists():
        return joblib.load(path)
    cols = settings[run.features]
    xd = dev[cols] if x_dev is None else x_dev
    xt = test[cols] if x_test is None else x_test
    out = M.train_predict(run, xd, dev[run.task].to_numpy(), xt, seed=seed, n_trials=n_trials)
    pipe = out.pop("pipeline")
    out["features_kept"] = list(pipe.named_steps["clean"].columns_) if "clean" in pipe.named_steps else list(xd.columns)
    out["run_id"] = rid
    tmp = path.with_suffix(".tmp")
    joblib.dump(out, tmp)
    tmp.replace(path)
    return out


def predictions_frame(run_id, task, ids, y, p, rule_tuned, rule_default):
    o = pd.DataFrame({"analysis": POST_HOC, "run_id": run_id, "NO": np.asarray(ids), "y": np.asarray(y)})
    if p.ndim == 2:
        for k, c in enumerate(E.CLASS):
            o[f"p_{c}"] = p[:, k]
    else:
        o["p"] = p
    o["pred_tuned"] = E.apply_rule(task, p, rule_tuned) if rule_tuned is not None else np.nan
    o["pred_default"] = E.apply_rule(task, p, rule_default)
    return o


# ---------------------------------------------------------------- metrics missing from evaluation.py
def extra_metrics(task, y, p, rule):
    """Per-class sensitivity at 80% specificity (t1 ngr / pre; dm exists already) and negative predictive value (t2)."""
    y = np.asarray(y)
    if task == "t1":
        return {f"sens_at_spec80_{n}": E.sens_at_spec(y == k, p[:, k]) for k, n in enumerate(E.CLASS) if n != "dm"}
    pred = E.apply_rule(task, p, rule)
    neg = pred == 0
    return {"npv": float((y[neg] == 0).mean()) if neg.any() else np.nan}


def brier_constant(task, y, prevalence):
    """Brier score of a predictor that always outputs the dev-set class prevalence (same formula as evaluation.py)."""
    y = np.asarray(y)
    if task == "t1":
        return float(np.mean(np.sum((np.eye(3)[y] - np.asarray(prevalence)) ** 2, axis=1)))
    return float(np.mean((y - prevalence) ** 2))


def _logit(p, eps):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p, eps=1e-4):
    """Logistic recalibration: slope = b in logit(P(y)) = a + b logit(p); intercept = calibration-in-the-large,
    the a in logit(P(y)) = a + logit(p) (slope fixed at 1). Ideal values 1 and 0. p is clipped to [eps, 1 - eps]."""
    y = np.asarray(y, dtype=float)
    z = _logit(np.asarray(p, dtype=float), eps)
    # slope: newton on (a, b)
    beta = np.zeros(2)
    xm = np.column_stack([np.ones_like(z), z])
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(xm @ beta)))
        w = mu * (1 - mu)
        step = np.linalg.solve(xm.T @ (xm * w[:, None]) + 1e-10 * np.eye(2), xm.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    # intercept with offset
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + z)))
        step = (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-12)
        a += step
        if abs(step) < 1e-12:
            break
    return {"cal_slope": float(beta[1]), "cal_intercept": float(a)}


def calibration_all(task, y, p):
    """Slope and intercept per class (one vs rest); t2 = DM only."""
    y = np.asarray(y)
    if task == "t2":
        return {f"{k}_dm": v for k, v in calibration_slope_intercept(y, p).items()}
    out = {}
    for k, n in enumerate(E.CLASS):
        out |= {f"{key}_{n}": v for key, v in calibration_slope_intercept(y == k, p[:, k]).items()}
    return out


def bootstrap(task, y, p, fn, n_boot=N_BOOT, seed=0):
    """Percentile ci of fn(y_i, p_i) -> dict, with the same resamples as evaluation.bootstrap_ci (same seed, same
    rule for skipping draws without every class), so its cis line up with test_metrics_ci.csv."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    point = fn(y, p)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < (3 if task == "t1" else 2):
            continue
        draws.append(fn(y[i], p[i]))
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"estimate": pd.Series(point), "ci_low": draws.quantile(0.025),
                         "ci_high": draws.quantile(0.975), "n_boot_used": len(draws)})


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    d = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def calibration_bins(y, s, n_bins):
    """Quantile bins: mean predicted, observed fraction and Wilson 95% interval per bin."""
    y = np.asarray(y).astype(int)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for j in range(len(edges) - 1):
        m = b == j
        if not m.any():
            continue
        lo, hi = wilson(y[m].sum(), m.sum())
        rows.append({"bin": j, "n": int(m.sum()), "events": int(y[m].sum()), "mean_pred": float(s[m].mean()),
                     "observed": float(y[m].mean()), "obs_low": lo, "obs_high": hi})
    return pd.DataFrame(rows)


def save_fig(fig, path):
    path = Path(path)
    for ext in [".png", ".pdf"]:
        fig.savefig(path.with_suffix(ext), dpi=300, bbox_inches="tight")
    print("saved", path.with_suffix(".png").name, "+ pdf")


def holm_by(df, by, col="p", out="p_holm"):
    df = df.copy()
    df[out] = np.nan
    for _, g in df.groupby(by):
        df.loc[g.index, out] = E.holm(g[col].to_numpy())
    return df


def bootstrap_p(d):
    """Two-sided paired-bootstrap p that is never 0: (count + 1) / (B + 1), count = 2 * min(#d <= 0, #d >= 0),
    B = resamples used. With B = 1,000 the smallest possible value is 1/1001 (< 0.001)."""
    d = np.asarray(d)
    count = 2 * min((d <= 0).sum(), (d >= 0).sum())
    return min((count + 1) / (len(d) + 1), 1.0)


def fmt_p(p):
    """p for text and tables: '< 0.001' below 0.001, else three decimals (a p is never written as 0)."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def paired_bootstrap(task, y, p_a, p_b, fn, n_boot=N_BOOT, seed=0):
    """fn(a) - fn(b) on the same resamples as evaluation.bootstrap_diff (same seed, same rule for skipping draws
    without every class); p from bootstrap_p."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < (3 if task == "t1" else 2):
            continue
        d.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    d = np.array(d)
    return {"diff": fn(y, p_a) - fn(y, p_b), "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975),
            "p": bootstrap_p(d), "n_boot_used": len(d)}


def bootstrap_diff(task, y, p_a, p_b, metric, n_boot=N_BOOT, seed=0):
    """evaluation.bootstrap_diff with the p of bootstrap_p (diff and ci unchanged)."""
    return paired_bootstrap(task, y, p_a, p_b, lambda yy, pp: E.ranking_metrics(task, yy, pp)[metric], n_boot, seed)


def delong_ci(y, s1, s2):
    """DeLong difference with its normal 95% ci (from the same z)."""
    a1, a2, z, p = E.delong_test(y, s1, s2)
    se = (a1 - a2) / z if z != 0 else np.nan
    q = stats.norm.ppf(0.975)
    return {"auroc_a": a1, "auroc_b": a2, "diff": a1 - a2, "ci_low": a1 - a2 - q * se, "ci_high": a1 - a2 + q * se,
            "z": z, "p": p}
