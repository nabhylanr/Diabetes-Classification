"""Models, imbalance strategies, nested tuning and the cross-validation runner with checkpoints."""
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

if sys.platform == "darwin":            # torch and xgboost each ship libomp; with more than one OpenMP thread they segfault
    os.environ.setdefault("OMP_NUM_THREADS", "1")
try:                                    # torch must load its OpenMP runtime before xgboost on macOS, else tabpfn segfaults
    import torch  # noqa: F401
except ImportError:
    pass
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import evaluation as ev
from .data import RESULTS, Cleaner

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

MODELS = ["lr", "rf", "xgb", "tabpfn"]
MODEL_NAMES = {"cdrs": "CDRS", "lr": "LR", "rf": "RF", "xgb": "XGBoost", "tabpfn": "TabPFN"}
IMBALANCE = {"i0": "none", "i1": "random oversampling", "i2": "random undersampling",
             "i3": "balanced class / sample weights", "i4": "threshold tuning"}
APPLICABLE = {"lr": ["i0", "i1", "i2", "i3"], "rf": ["i0", "i1", "i2", "i3"], "xgb": ["i0", "i1", "i2", "i3"],
              "tabpfn": ["i0", "i1", "i2"], "cdrs": ["i0"]}
NATIVE_MISSING = {"xgb", "tabpfn"}       # these models get the data without imputation
INNER_SPLITS = 3
TABPFN_VERSION = "v3.5"                 # pinned so results do not change when the library default moves
CHECKPOINTS = RESULTS / "checkpoints"


def _load_dotenv():
    """Read KEY=VALUE lines from a .env file in the repo or its parent folder into os.environ.

    Lets TABPFN_TOKEN live in a local, git-ignored file instead of a system-wide variable. A variable that is already
    set is never overwritten. The value is never printed.
    """
    root = RESULTS.parent
    for path in [root / ".env", root.parent / ".env"]:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value:
                os.environ.setdefault(key, value)


_load_dotenv()


# ---------------------------------------------------------------- clinical score
CDRS_MAX_POINTS = {"Age": 18, "male": 2, "BMI": 5, "waist1": 10, "Bpsys": 10, "DMfamilyHistory": 6}   # sums to 51


def cdrs_max(columns) -> int:
    """Largest score reachable with the components that exist in `columns` (51 when all six are present)."""
    return sum(v for k, v in CDRS_MAX_POINTS.items() if k in columns)


def cdrs_points(x: pd.DataFrame) -> np.ndarray:
    """Chinese Diabetes Risk Score (Zhou et al., 2013). Range 0 to 51, cut-off 25.

    A component whose column is absent from `x` adds no points (partial score, used where a dataset lacks e.g.
    waist circumference). With all six columns present the result is the published score.
    """
    pts = np.zeros(len(x))
    if "Age" in x:
        pts += pd.cut(x["Age"], [-np.inf, 25, 35, 40, 45, 50, 55, 60, 65, np.inf], right=False,
                      labels=[0, 4, 8, 11, 12, 13, 15, 16, 18]).astype(float).to_numpy()
    if "male" in x:
        pts += 2 * x["male"].to_numpy()
    if "BMI" in x:
        pts += pd.cut(x["BMI"], [-np.inf, 22, 24, 30, np.inf], right=False, labels=[0, 1, 3, 5]).astype(float).to_numpy()
    if "waist1" in x:
        male = x["male"].to_numpy() == 1 if "male" in x else np.zeros(len(x), bool)
        waist_m = pd.cut(x["waist1"], [-np.inf, 75, 80, 85, 90, 95, np.inf], right=False, labels=[0, 3, 5, 7, 8, 10]).astype(float)
        waist_f = pd.cut(x["waist1"], [-np.inf, 70, 75, 80, 85, 90, np.inf], right=False, labels=[0, 3, 5, 7, 8, 10]).astype(float)
        pts += np.where(male, waist_m, waist_f)
    if "Bpsys" in x:
        pts += pd.cut(x["Bpsys"], [-np.inf, 110, 120, 130, 140, 150, 160, np.inf], right=False,
                      labels=[0, 1, 3, 6, 7, 8, 10]).astype(float).to_numpy()
    if "DMfamilyHistory" in x:
        pts += 6 * x["DMfamilyHistory"].to_numpy()
    return pts


class CDRS(ClassifierMixin, BaseEstimator):
    """The score wrapped as an estimator. fit only stores training medians for missing components."""

    def fit(self, x, y):
        self.median_ = x.median()
        self.max_points_ = cdrs_max(x.columns)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x):
        p = cdrs_points(x.fillna(self.median_)) / self.max_points_
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------- tabpfn
@lru_cache(maxsize=1)
def tabpfn_available() -> bool:
    """True when tabpfn is installed and its weights can be loaded (needs TABPFN_TOKEN on first use)."""
    try:
        from tabpfn import TabPFNClassifier
        x = np.random.default_rng(0).normal(size=(40, 3))
        from tabpfn.constants import ModelVersion
        TabPFNClassifier.create_default_for_version(ModelVersion(TABPFN_VERSION), n_estimators=1, device="cpu").fit(
            x, np.arange(40) % 2).predict_proba(x[:2])
        return True
    except Exception as e:  # noqa: BLE001
        print(f"tabpfn not available, its runs are skipped: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
        return False


def tabpfn_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# None = one TabPFN on the whole training data (main data, NHANES, IPDD). A number = TabPFNPartitionEnsemble with at
# most that many training rows per member; set by the notebook of a dataset too large for gpu memory (Chen).
TABPFN_MAX_CONTEXT = None
# None = TabPFN default. "fit_with_cache" keeps the fitted context in memory and makes prediction about 10x faster on
# an Apple M5 (probabilities differ by at most about 4e-4); set by the Chen notebook.
TABPFN_FIT_MODE = None


def _tabpfn(seed, params):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if TABPFN_FIT_MODE is not None:
        params = {"fit_mode": TABPFN_FIT_MODE, **params}
    return TabPFNClassifier.create_default_for_version(
        ModelVersion(TABPFN_VERSION), random_state=seed, device=tabpfn_device(), ignore_pretraining_limits=True,
        **params)


class TabPFNPartitionEnsemble(ClassifierMixin, BaseEstimator):
    """TabPFN for training sets that do not fit in gpu memory as one context.

    The training rows are split into k = ceil(n / max_context) disjoint, label-stratified parts; one TabPFN is fitted
    on each part and the predicted probabilities are averaged. Every training row is used exactly once. With
    n <= max_context it is a single TabPFN on all rows. Predictions are made in batches of PREDICT_BATCH rows.

    `fit` only stores the parts; each member is fitted inside `predict_proba`, used and freed before the next one, so
    only one member is in gpu memory at a time (fitting a TabPFN is cheap, predicting is the costly step).
    """

    def __init__(self, max_context=10_000, random_state=0, tabpfn_params=None):
        self.max_context = max_context
        self.random_state = random_state
        self.tabpfn_params = tabpfn_params

    def fit(self, x, y):
        y = np.asarray(y)
        n = len(y)
        k = int(np.ceil(n / self.max_context))
        if k <= 1:
            parts = [np.arange(n)]
        else:
            cv = StratifiedKFold(k, shuffle=True, random_state=self.random_state)
            parts = [part for _, part in cv.split(np.zeros(n), y)]
        rows = (lambda i: x.iloc[i]) if hasattr(x, "iloc") else (lambda i: x[i])
        self.parts_ = [(rows(p), y[p]) for p in parts]
        self.part_sizes_ = [len(p) for p in parts]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x):
        rows = (lambda a, b: x.iloc[a:b]) if hasattr(x, "iloc") else (lambda a, b: x[a:b])
        out = np.zeros((len(x), len(self.classes_)))
        for xp, yp in self.parts_:
            m = _tabpfn(self.random_state, dict(self.tabpfn_params or {})).fit(xp, yp)
            for a in range(0, len(x), PREDICT_BATCH):
                out[a:a + PREDICT_BATCH] += m.predict_proba(rows(a, a + PREDICT_BATCH))
            del m
            _free_gpu()
        return out / len(self.parts_)


def _free_gpu():
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- estimators
def default_params(model):
    return {"lr": {"C": 1.0, "penalty": "l2"}, "rf": {"n_estimators": 500}, "xgb": {}, "tabpfn": {}, "cdrs": {}}[model]


def suggest(model, trial):
    if model == "lr":
        p = {"C": trial.suggest_float("C", 1e-3, 10, log=True),
             "penalty": trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet"])}
        if p["penalty"] == "elasticnet":
            p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
        return p
    if model == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
                "max_features": trial.suggest_float("max_features", 0.05, 0.8)}
    if model == "xgb":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "n_estimators": trial.suggest_int("n_estimators", 50, 600, step=50),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50, log=True)}
    if model == "tabpfn":
        return {"n_estimators": trial.suggest_categorical("n_estimators", [1, 2, 4, 8]),
                "softmax_temperature": trial.suggest_float("softmax_temperature", 0.5, 1.5)}
    raise ValueError(model)


def make_model(model, imbalance, params, seed):
    weight = "balanced" if imbalance == "i3" else None
    if model == "lr":
        p = dict(params)
        penalty = p.pop("penalty", "l2")
        l1 = {"l2": 0.0, "l1": 1.0}.get(penalty, p.pop("l1_ratio", 0.5))
        p.pop("l1_ratio", None)
        solver = "lbfgs" if l1 == 0 else "saga"
        return LogisticRegression(l1_ratio=l1, solver=solver, max_iter=5000, class_weight=weight, random_state=seed, **p)
    if model == "rf":
        return RandomForestClassifier(class_weight=weight, n_jobs=1, random_state=seed, **params)
    if model == "xgb":
        return XGBClassifier(n_jobs=1, random_state=seed, tree_method="hist", verbosity=0, **params)
    if model == "tabpfn":
        if TABPFN_MAX_CONTEXT is not None:
            return TabPFNPartitionEnsemble(TABPFN_MAX_CONTEXT, seed, params)
        return _tabpfn(seed, params)
    if model == "cdrs":
        return CDRS()
    raise ValueError(model)


def make_pipeline(model, imbalance="i0", params=None, seed=0, clean=True):
    """cleaner -> scaler (lr) -> sampler (i1, i2, training data only) -> model."""
    params = default_params(model) if params is None else params
    if model == "cdrs":
        return Pipeline([("model", CDRS())])
    steps = [("clean", Cleaner(impute=model not in NATIVE_MISSING) if clean else "passthrough")]
    if model == "lr":
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    if imbalance == "i1":
        steps.append(("sample", RandomOverSampler(random_state=seed)))
    elif imbalance == "i2":
        steps.append(("sample", RandomUnderSampler(random_state=seed)))
    steps.append(("model", make_model(model, imbalance, params, seed)))
    return Pipeline(steps)


def fit_pipeline(pipe, model, imbalance, x, y):
    if model == "xgb" and imbalance == "i3":
        return pipe.fit(x, y, model__sample_weight=compute_sample_weight("balanced", y))
    return pipe.fit(x, y)


PREDICT_BATCH_FROM = 5000               # tabpfn: inputs above this size are predicted in batches (only Chen); the
PREDICT_BATCH = 1000                    # main data and NHANES stay below it and are predicted exactly as before.
                                        # A batch of 5000 filled a 16 GB gpu and spilled to shared memory (about 3x slower)


def predict(pipe, task, x):
    if isinstance(pipe.steps[-1][1], BaseEstimator) and type(pipe.steps[-1][1]).__name__ == "TabPFNClassifier" \
            and len(x) > PREDICT_BATCH_FROM:
        # each test row attends only to the training rows, so batching does not change the predictions
        p = np.vstack([pipe.predict_proba(x.iloc[i:i + PREDICT_BATCH]) for i in range(0, len(x), PREDICT_BATCH)])
    else:
        p = pipe.predict_proba(x)
    return p if task == "t1" else p[:, 1]


# ---------------------------------------------------------------- one training / prediction step
@dataclass(frozen=True)
class Run:
    task: str                   # t1, t2, t3
    features: str               # f1, f2, f3, cdrs
    model: str                  # cdrs, lr, rf, xgb, tabpfn
    imbalance: str = "i0"       # i0 to i3 (i4 = tuned decision rule, reported from every run)
    tuning: str = "default"     # default or tuned
    thresholds: bool = True     # choose a decision rule on inner validation folds
    train_size: int | None = None
    sub_seed: int = 0

    @property
    def id(self):
        parts = [self.task, self.features, self.model, self.imbalance, self.tuning]
        if self.train_size is not None:
            parts += [f"n{self.train_size}", f"s{self.sub_seed}"]
        if not self.thresholds:
            parts.append("nothr")
        return "__".join(parts)


def _score(task, y, p):
    if task == "t1":
        return log_loss(y, np.clip(p, 1e-15, 1), labels=[0, 1, 2])
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return log_loss(y, np.column_stack([1 - pc, pc]), labels=[0, 1])


def _oof_shape(task, n):
    return np.zeros((n, 3)) if task == "t1" else np.zeros(n)


def tune(run, x, y, seed, n_trials):
    """Optuna search on an inner 3-fold cv of the training data. Objective = log loss.

    returns (best params, inner out-of-fold predictions of the best params, study table)
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    inner = list(StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(x, y))
    cleaned = []                                    # fit the cleaner once per inner fold, not once per trial
    for tr, va in inner:
        c = Cleaner(impute=run.model not in NATIVE_MISSING).fit(x.iloc[tr])
        cleaned.append((c.transform(x.iloc[tr]), y[tr], c.transform(x.iloc[va]), va))
    oofs = {}

    def objective(trial):
        params = suggest(run.model, trial)
        oof = _oof_shape(run.task, len(y))
        for xtr, ytr, xva, va in cleaned:
            pipe = make_pipeline(run.model, run.imbalance, params, seed, clean=False)
            fit_pipeline(pipe, run.model, run.imbalance, xtr, ytr)
            oof[va] = predict(pipe, run.task, xva)
        oofs[trial.number] = oof
        return _score(run.task, y, oof)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(_default_as_trial(run.model))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    params = suggest(run.model, optuna.trial.FixedTrial(best.params))
    return params, oofs[best.number], study.trials_dataframe()[["number", "value"]]


def _default_as_trial(model):
    """First trial = a configuration close to the library default, so the search starts from a known baseline."""
    return {"lr": {"C": 1.0, "penalty": "l2"},
            "rf": {"n_estimators": 500, "max_depth": 20, "min_samples_leaf": 1, "max_features": 0.1},
            "xgb": {"learning_rate": 0.3, "max_depth": 6, "n_estimators": 100, "subsample": 1.0,
                    "colsample_bytree": 1.0, "min_child_weight": 1, "reg_lambda": 1.0},
            "tabpfn": {"n_estimators": 8, "softmax_temperature": 0.9}}[model]


def inner_oof(run, x, y, params, seed):
    """Out-of-fold predictions on an inner 3-fold cv (for choosing the decision rule)."""
    if run.model == "cdrs":                          # not fitted: the training data itself is out-of-sample
        return predict(make_pipeline("cdrs").fit(x, y), run.task, x)
    oof = _oof_shape(run.task, len(y))
    for tr, va in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(x, y):
        pipe = make_pipeline(run.model, run.imbalance, params, seed)
        fit_pipeline(pipe, run.model, run.imbalance, x.iloc[tr], y[tr])
        oof[va] = predict(pipe, run.task, x.iloc[va])
    return oof


def train_predict(run, x_tr, y_tr, x_te, seed, n_trials=30):
    """Tune (optional), choose the decision rule on inner folds, fit on all training data and predict x_te."""
    t0 = time.time()
    oof = None
    if run.tuning == "tuned":
        params, oof, _ = tune(run, x_tr, y_tr, seed, n_trials)
    else:
        params = default_params(run.model)
    rule_t = None
    if run.thresholds:
        if oof is None:
            oof = inner_oof(run, x_tr, y_tr, params, seed)
        rule_t = ev.tune_rule(run.task, y_tr, oof)
    pipe = make_pipeline(run.model, run.imbalance, params, seed)
    fit_pipeline(pipe, run.model, run.imbalance, x_tr, y_tr)
    p = predict(pipe, run.task, x_te)
    return {"proba": p, "params": params, "rule_default": ev.default_rule(run.task, run.model), "rule_tuned": rule_t,
            "pipeline": pipe, "seconds": time.time() - t0}


# ---------------------------------------------------------------- cross-validation runner
def _seed(fold):
    return 42 + 10 * fold["repeat"] + fold["fold"]


def run_fold(run, x, y, fold, n_trials, strata=None):
    tr, va = fold["train"], fold["val"]
    if run.train_size is not None and run.train_size < len(tr):
        tr, _ = train_test_split(tr, train_size=run.train_size, random_state=run.sub_seed,
                                 stratify=None if strata is None else strata[tr])
    out = train_predict(run, x.iloc[tr], y[tr], x.iloc[va], _seed(fold), n_trials)
    pipe = out.pop("pipeline")
    kept = pipe.named_steps["clean"].columns_ if "clean" in pipe.named_steps else list(x.columns)
    m = ev.all_metrics(run.task, y[va], out["proba"], out["rule_default"], out["rule_tuned"])
    counts = np.bincount(y[tr], minlength=3 if run.task == "t1" else 2)
    return {"run": asdict(run), "run_id": run.id, "repeat": fold["repeat"], "fold": fold["fold"], "val": va,
            "y": y[va], "n_train": len(tr), "train_counts": counts.tolist(), "n_features": len(kept),
            "features_kept": list(kept), "metrics": m, **out}


def _job(run, x, y, fold, n_trials, strata, path):
    res = run_fold(run, x, y, fold, n_trials, strata)
    tmp = path.with_suffix(".tmp")
    joblib.dump(res, tmp)
    tmp.replace(path)


def run_experiment(runs, dev, settings, folds, n_jobs=-1, n_trials=30, n_trials_tabpfn=10, strata=None, verbose=True,
                   ckpt=None):
    """Run every (run, fold) pair, skipping finished checkpoints. Returns the list of fold results.

    checkpoints are shared by all notebooks (results/checkpoints/<run id>/), so a run that an earlier stage already
    finished is loaded instead of recomputed. Pass another `ckpt` folder for a different dataset.
    """
    ckpt = CHECKPOINTS if ckpt is None else Path(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    runs = [r for r in runs if r.model != "tabpfn" or tabpfn_available()]
    todo = {"cpu": [], "tabpfn": []}
    for r in runs:
        (ckpt / r.id).mkdir(exist_ok=True)
        for f in folds:
            path = ckpt / r.id / f"r{f['repeat']}_f{f['fold']}.joblib"
            if not path.exists():
                todo["tabpfn" if r.model == "tabpfn" else "cpu"].append((r, f, path))
    if verbose:
        print(f"{len(runs)} runs x {len(folds)} folds, {len(todo['cpu']) + len(todo['tabpfn'])} fold jobs to run")
    t0 = time.time()
    xs = {s: dev[cols] for s, cols in settings.items()}
    ys = {t: dev[t].to_numpy() for t in ["t1", "t2", "t3"] if t in dev}     # some datasets have only some tasks
    if todo["cpu"]:
        joblib.Parallel(n_jobs=n_jobs, verbose=0)(
            joblib.delayed(_job)(r, xs[r.features], ys[r.task], f, n_trials, strata, p) for r, f, p in todo["cpu"])
    for r, f, p in todo["tabpfn"]:                        # gpu / mps: one at a time
        _job(r, xs[r.features], ys[r.task], f, n_trials_tabpfn, strata, p)
    if verbose:
        print(f"done in {time.time() - t0:.0f} s")
    return [joblib.load(ckpt / r.id / f"r{f['repeat']}_f{f['fold']}.joblib") for r in runs for f in folds]


def collect(results, dev):
    """Turn fold results into (fold metrics, out-of-fold predictions, fold parameters) tables."""
    rows, oof, params = [], [], []
    for res in results:
        info = {"run_id": res["run_id"], **res["run"]}
        rows.append({**info, "repeat": res["repeat"], "fold": res["fold"], "n_train": res["n_train"],
                     "n_features": res["n_features"], "seconds": res["seconds"], **res["metrics"]})
        o = pd.DataFrame({"run_id": res["run_id"], "repeat": res["repeat"], "fold": res["fold"],
                          "NO": dev["NO"].to_numpy()[res["val"]], "y": res["y"]})
        p = res["proba"]
        if p.ndim == 2:
            for k, n in enumerate(ev.CLASS):
                o[f"p_{n}"] = p[:, k]
        else:
            o["p"] = p
        oof.append(o)
        params.append({"run_id": res["run_id"], "repeat": res["repeat"], "fold": res["fold"],
                       "params": json.dumps(res["params"]), "rule_tuned": json.dumps(res["rule_tuned"]),
                       "train_counts": json.dumps(res["train_counts"])})
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), pd.DataFrame(params)


def save_tables(out_dir, **tables):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = out_dir / (f"{name}.csv.gz" if name == "oof" else f"{name}.csv")
        df.to_csv(path, index=False)
        print("saved", path.relative_to(out_dir.parents[1]))


def versions():
    import platform
    import optuna
    import sklearn
    import xgboost
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "optuna": optuna.__version__}
    try:
        import tabpfn
        v["tabpfn"] = tabpfn.__version__
    except ImportError:
        pass
    v["cpu_count"] = os.cpu_count()
    return v
