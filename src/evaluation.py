"""Metrics, decision rules (default and tuned thresholds) and statistical tests."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, cohen_kappa_score,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score, roc_curve,
)

CLASS = ["ngr", "pre", "dm"]
KEY_METRICS = {
    "t1": ["auroc", "auroc_pre", "auroc_dm", "auprc_pre", "auprc_dm", "t_f1_macro", "t_recall_pre", "t_recall_dm",
           "t_balanced_acc", "d_f1_macro", "brier"],
    "t2": ["auroc", "auprc", "sens_at_spec80", "t_f1_macro", "t_recall", "t_precision", "t_balanced_acc",
           "d_f1_macro", "brier"],
}
KEY_METRICS["t3"] = KEY_METRICS["t2"]
RANK_METRIC = {"t1": "auroc", "t2": "auroc", "t3": "auroc"}
PR_METRIC = {"t1": "auprc_dm", "t2": "auprc", "t3": "auprc"}


# ---------------------------------------------------------------- decision rules
def default_rule(task, model=None):
    """Argmax for three classes, 0.5 for binary (cdrs: its published cut-off of 25 points)."""
    if task == "t1":
        return {"weights": [1.0, 1.0, 1.0]}
    return {"threshold": 25 / 51 if model == "cdrs" else 0.5}


def tune_rule(task, y, p):
    """Choose the rule that maximises f1 macro on (inner validation) predictions."""
    y = np.asarray(y)
    if task == "t1":
        grid = np.geomspace(0.25, 16, 25)
        best = (-1, None)
        for w1 in grid:
            for w2 in grid:
                w = np.array([1.0, w1, w2])
                s = f1_score(y, (p * w).argmax(1), average="macro", zero_division=0)
                if s > best[0]:
                    best = (s, w.tolist())
        return {"weights": best[1]}
    cand = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    scores = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in cand]
    return {"threshold": float(cand[int(np.argmax(scores))])}


def apply_rule(task, p, rule):
    if task == "t1":
        return (p * np.asarray(rule["weights"])).argmax(1)
    return (p >= rule["threshold"]).astype(int)


# ---------------------------------------------------------------- metrics
def sens_at_spec(y, s, spec=0.8):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= 1 - spec].max())


def ranking_metrics(task, y, p):
    y = np.asarray(y)
    if task == "t1":
        out = {"auroc": roc_auc_score(y, p, multi_class="ovr", average="macro"),
               "log_loss": log_loss(y, np.clip(p, 1e-15, 1), labels=[0, 1, 2]),
               "brier": float(np.mean(np.sum((np.eye(3)[y] - p) ** 2, axis=1)))}
        for k, n in enumerate(CLASS):
            out[f"auroc_{n}"] = roc_auc_score(y == k, p[:, k])
            out[f"auprc_{n}"] = average_precision_score(y == k, p[:, k])
        out["sens_at_spec80_dm"] = sens_at_spec(y == 2, p[:, 2])
        return out
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "log_loss": log_loss(y, np.column_stack([1 - pc, pc]), labels=[0, 1]),
            "brier": brier_score_loss(y, np.clip(p, 0, 1)), "sens_at_spec80": sens_at_spec(y, p)}


def decision_metrics(task, y, pred, prefix=""):
    y = np.asarray(y)
    out = {"f1_macro": f1_score(y, pred, average="macro", zero_division=0),
           "balanced_acc": balanced_accuracy_score(y, pred), "accuracy": accuracy_score(y, pred)}
    if task == "t1":
        rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        pre = precision_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        for k, n in enumerate(CLASS):
            out[f"recall_{n}"], out[f"precision_{n}"] = rec[k], pre[k]
        out["qwk"] = cohen_kappa_score(y, pred, weights="quadratic")
    else:
        out["recall"] = recall_score(y, pred, zero_division=0)
        out["precision"] = precision_score(y, pred, zero_division=0)
        out["specificity"] = recall_score(1 - y, 1 - pred, zero_division=0)
    return {prefix + k: v for k, v in out.items()}


def all_metrics(task, y, p, rule_default, rule_tuned):
    """Ranking metrics plus decision metrics under the default rule (prefix d_) and the tuned rule (prefix t_)."""
    out = ranking_metrics(task, y, p)
    out |= decision_metrics(task, y, apply_rule(task, p, rule_default), "d_")
    if rule_tuned is not None:
        out |= decision_metrics(task, y, apply_rule(task, p, rule_tuned), "t_")
    return out


def summarize(fold_metrics: pd.DataFrame, by, metrics=None) -> pd.DataFrame:
    """Mean and std over folds per run."""
    metrics = metrics or [c for c in fold_metrics.select_dtypes("number").columns if c not in ("repeat", "fold", "sub_seed")]
    g = fold_metrics.groupby(by, sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    out.insert(0, "n_folds", g.size())
    return out.reset_index()


def mean_std(summary: pd.DataFrame, by, metrics) -> pd.DataFrame:
    """Readable table with 'mean ± std' cells."""
    out = summary[by].copy()
    for m in metrics:
        if f"{m}_mean" in summary:
            out[m] = summary[f"{m}_mean"].map("{:.3f}".format) + " ± " + summary[f"{m}_std"].map("{:.3f}".format)
    return out


# ---------------------------------------------------------------- statistical tests
def corrected_ttest(diff, test_train_ratio=0.25):
    """Nadeau and Bengio corrected resampled t-test for paired fold differences (k folds x r repeats).

    test_train_ratio = n_test / n_train = 1 / (k - 1) for k-fold cv.
    """
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    var = d.var(ddof=1)
    if n < 2 or var == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / n + test_train_ratio) * var)
    return float(t), float(2 * stats.t.sf(abs(t), n - 1))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1)
    out[ok] = tmp
    return out


def paired_comparisons(fold_metrics, pairs, metric, key="run_id", ratio=0.25):
    """Compare runs fold by fold. pairs = list of (label, run_a, run_b); difference is a - b. Holm within the call."""
    w = fold_metrics.pivot_table(index=["repeat", "fold"], columns=key, values=metric)
    rows = []
    for label, a, b in pairs:
        if a not in w or b not in w:
            continue
        both = w[[a, b]].dropna()
        d = both[a] - both[b]
        t, p = corrected_ttest(d, ratio)
        rows.append({"comparison": label, "a": a, "b": b, "metric": metric, "n_folds": len(d),
                     "mean_a": both[a].mean(), "mean_b": both[b].mean(), "diff": d.mean(), "diff_std": d.std(),
                     "a_better_%": 100 * (d > 0).mean(), "t": t, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"])
    return out


def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, s1, s2):
    """DeLong test for two correlated AUROCs on the same people. Returns (auc1, auc2, z, p)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([s1, s2])
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(var)
    return float(auc[0]), float(auc[1]), float(z), float(2 * stats.norm.sf(abs(z)))


def bootstrap_ci(task, y, p, rule, n_boot=1000, seed=0, alpha=0.05):
    """Point estimate and percentile bootstrap ci for every metric (decision metrics under `rule`)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    point = ranking_metrics(task, y, p) | decision_metrics(task, y, apply_rule(task, p, rule))
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < (3 if task == "t1" else 2):
            continue
        pi = p[i]
        draws.append(ranking_metrics(task, y[i], pi) | decision_metrics(task, y[i], apply_rule(task, pi, rule)))
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"estimate": pd.Series(point),
                         "ci_low": draws.quantile(alpha / 2), "ci_high": draws.quantile(1 - alpha / 2)})


def bootstrap_diff(task, y, p_a, p_b, metric, n_boot=1000, seed=0):
    """Paired bootstrap of metric(a) - metric(b) on the same people (used for three-class macro auroc)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < (3 if task == "t1" else 2):
            continue
        d.append(ranking_metrics(task, y[i], p_a[i])[metric] - ranking_metrics(task, y[i], p_b[i])[metric])
    d = np.array(d)
    est = ranking_metrics(task, y, p_a)[metric] - ranking_metrics(task, y, p_b)[metric]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": est, "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975), "p": min(p, 1.0)}
