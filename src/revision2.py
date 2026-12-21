"""Helpers for the second set of post hoc revision experiments (notebooks/14_revision2_*.py).

Adds only what revision.py and evaluation.py do not have: one set of bootstrap resample indices shared by every
prediction vector on a test set (drawn exactly as in revision.paired_bootstrap: same generator, same seed, same rule
that skips a draw without every class), metric draws on those indices from evaluation.ranking_metrics, testing at a
fixed capacity with ties resolved by their expected value, and net benefit.
"""
import joblib
import numpy as np
import pandas as pd

from . import data as D, evaluation as E, revision as R

OUT = D.RESULTS / "14_revision2"
N_BOOT = 10_000
POST_HOC = R.POST_HOC


def resample_indices(task, y, n_boot=N_BOOT, seed=0):
    """List of index arrays; identical to the draws R.paired_bootstrap / E.bootstrap_diff use with the same seed."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < (3 if task == "t1" else 2):
            continue
        out.append(i)
    return out


def _draws_one(task, y, p, idx, metrics):
    rows = np.empty((len(idx), len(metrics)))
    for b, i in enumerate(idx):
        m = E.ranking_metrics(task, y[i], p[i])
        rows[b] = [m[k] for k in metrics]
    return rows


def metric_draws(task, y, vectors, idx, metrics, n_jobs=4):
    """{key: DataFrame (resample x metric)} of E.ranking_metrics on the shared indices, plus the full-sample point
    estimates {key: Series}."""
    y = np.asarray(y)
    keys = list(vectors)
    res = joblib.Parallel(n_jobs=n_jobs, verbose=0)(
        joblib.delayed(_draws_one)(task, y, vectors[k], idx, metrics) for k in keys)
    draws = {k: pd.DataFrame(r, columns=metrics) for k, r in zip(keys, res)}
    point = {k: pd.Series({m: E.ranking_metrics(task, y, vectors[k])[m] for m in metrics}) for k in keys}
    return draws, point


def summarize(point, draws):
    """Point estimate (full test set), 95% percentile ci and R.bootstrap_p of a per-resample statistic."""
    d = np.asarray(draws)
    return {"estimate": float(point), "ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975)),
            "p": R.bootstrap_p(d), "n_boot_used": len(d)}


# ---------------------------------------------------------------- experiment 3
def capacity(y, s, q):
    """Flag the top round(q * n) by score; ties at the cut-off count with their expected value under random
    tie-breaking. Returns expected TP, sensitivity, precision, people tested per case found, cases per 1,000."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(y)
    k = int(np.floor(q * n + 0.5))
    cut = np.sort(s)[::-1][k - 1]
    above, tied = s > cut, s == cut
    w = (k - above.sum()) / tied.sum()
    tp = y[above].sum() + w * y[tied].sum()
    return {"k": k, "tp": tp, "sensitivity": tp / y.sum(), "precision": tp / k,
            "tested_per_case": k / tp if tp > 0 else np.inf, "cases_per_1000": 1000 * tp / n}


def net_benefit(y, p, pt):
    """Net benefit of testing people with p >= pt: TP/n - FP/n * pt / (1 - pt)."""
    y = np.asarray(y)
    t = np.asarray(p) >= pt
    n = len(y)
    return (np.sum(t & (y == 1)) - np.sum(t & (y == 0)) * pt / (1 - pt)) / n


def net_benefit_all(y, pt):
    prev = np.mean(y)
    return prev - (1 - prev) * pt / (1 - pt)
