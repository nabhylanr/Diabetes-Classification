"""Data loading, column groups (A to G), fixed preprocessing rules, temporal split and the per-fold cleaner.

Stage 1 (`prepare`) uses fixed rules only, so it is safe to run before the split.
Stage 2 (`Cleaner`) learns statistics from the data and is fitted on each training fold inside the pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "Dataset for diabetes research.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

TEXT_COLUMNS = ["Data", "EscDrinkD", "EyeDia"]
CLASS_NAMES = {0: "NGR", 1: "Prediabetes", 2: "DM"}
TASKS = {
    "t1": "three-class (NGR / prediabetes / DM)",
    "t2": "DM vs not DM",
    "t3": "any abnormality vs NGR",
}

# ---------------------------------------------------------------- column groups
HISTORY = ["Angina", "Arrhythmia", "PAD", "Hyper16", "Hyper13", "Blind", "CerebralHe", "CerebralIn",
           "TIA", "MI", "HF", "CAP", "Hypo14", "RF", "Amputation"]          # 0 / 1 / 9 = unknown
WBC_COUNTS = ["LYMPHcount", "MONOcount", "NEUTcount", "EOcount", "BASOcount", "LCcount", "ALYcount"]

_GROUPS = {
    "meta": {
        "id and survey date": ["NO", "Data"],
    },
    "A": {
        "demographics": ["Gender", "Age"],
        "anthropometry": ["Height", "Weight", "BMI", "waist1", "Waist2", "hip", "WHR", "leg", "Fat"],
        "blood pressure and heart rate": ["Bpsys", "Bpdia", "HR"],
        "lifestyle": ["Smoking", "SmokingRange", "Drinking", "DrinkYears", "Drink50g", "Tea"],
        "self-reported disease history": HISTORY + ["HypertenHis", "DyslipideHis", "WeightLoss", "Cancer", "cataract"],
        "family history of diabetes (summary of the four relatives)": ["DMfamilyHistory"],
    },
    "B": {
        "liver function and fib-4": ["ALT", "AST", "ASTALT", "GGT", "ALP", "TBIL", "DBIL", "TP", "ALB", "FIB4"],
        "hepatitis markers": ["HbsAg", "HCVAb"],
        "lipids": ["CHOL", "TG", "HDL", "LDL"],
        "kidney function and egfr": ["BUN", "SCRE", "SUA", "GFR"],
        "urine albumin": ["UCRE", "UmALB", "UMAUCR"],
        "complete blood count": ["WBC", "LC", "ALY", "RBC", "RDWCV", "RDWSD", "MCV", "HCT", "LYMPH", "MCH", "MCHC",
                                 "MPV", "BASO", "EO", "HGB", "PLT", "PDW", "PCT", "MONO", "NEUT", "PLCR"] + WBC_COUNTS,
    },
    "C": {
        "glycemic test outside the who 1999 label rule": ["HbA1c", "HPLC", "GA"],
        "fasting insulin and c-peptide (separate measurements, not glucose)": ["FINS", "FCP"],
    },
    "D": {
        "label-defining glucose": ["FPG", "PG2h", "GLU"],
        "glucose cut-off flags": ["FPGover7", "P2PGover11"],
        "computed from fasting glucose": ["HomaIR", "Homaβ", "ISIGutt"],
        "measured during the ogtt": ["INS2h", "CP2h"],
    },
    "E": {
        "label versions": ["DM", "DMnew3class", "PGclass3", "PGclass6", "DMhis"],
        "label-derived leak (VAR00001 = 9 only when fpg >= 6.1)": ["VAR00001"],
        "label-derived leak (1 when mcv < 80 and glucose abnormal, 99.7% match)": ["ThalussemiaAND"],
        "suspicious, undefined in the dictionary, ablation shows no gain": ["ThalussemiaOR", "ThalussemiaHPLC", "DMhighrisk"],
        "study markers defined with glucose or diagnosis": ["filter", "GAstudy", "GAnum"],
    },
    "F": {
        "post-diagnosis complications": ["DF", "MADPN", "TFDPN", "DR", "DRyd", "EyeDia"],
        "diabetes awareness questionnaire": ["Known", "OPD", "ToChilren", "DietExcise", "Compl", "Check", "GlucoseLev"],
    },
    "G": {
        "categorical cut-off of a numeric column": [
            "Age3Group", "AgeGroup", "BMI4Class", "overweight", "obesity", "WGOCobBMI", "BMI25", "WC9085", "WC8580",
            "WC9080", "BP13085", "WHO1999hbp", "Fat2Class", "Fat3Class", "ALTn", "TBILn", "FIB4n", "TGdis",
            "DysHDLIDFNCEP", "JCDHDLdis", "CDSdyelip", "highCr", "HighUA", "HighUmALB", "ACR3degree", "HighACR",
            "Hb4per", "Anemia", "GFR5lev", "GFR6levG5", "EUGFRabACR012", "EUGFR90UACR01", "EUGFR60abACR012",
            "UACRGFR", "DN", "Smoking2", "Drinking2", "A1cover6575", "CDSMS"],
        "arithmetic duplicate (ALT.1 = sqrt ALT, GLO = TP - ALB, AG = ALB / GLO, IDBIL = TBIL - DBIL)": [
            "ALT.1", "GLO", "AG", "IDBIL"],
        "per-relative answers, summarised by DMfamilyHistory": ["FatherDM", "MotherDM", "BSDM", "ChildDM"],
        "follow-up questions asked only to smokers or drinkers, mostly blank": [
            "SmokingAge", "DrinkingAge", "EscDrink", "EscDrinkM", "EscDrinkT", "EscDrinkR", "EscDrinkO", "EscDrinkD"],
    },
}
GROUP_USE = {"meta": "kept as id", "A": "f1, f2, f3", "B": "f2, f3", "C": "f3 only",
             "D": "never used", "E": "never used", "F": "never used", "G": "dropped, numeric originals kept"}

# derived columns created by prepare()
DERIVED = {"male": "A", "history_missing": "A"}
CDRS_COLUMNS = ["Age", "male", "BMI", "waist1", "Bpsys", "DMfamilyHistory"]


def column_groups() -> pd.DataFrame:
    rows = [{"column": c, "group": g, "reason": r, "use": GROUP_USE[g]}
            for g, reasons in _GROUPS.items() for r, cols in reasons.items() for c in cols]
    out = pd.DataFrame(rows)
    dup = out["column"][out["column"].duplicated()]
    if len(dup):
        raise ValueError(f"column assigned twice: {sorted(dup)}")
    return out


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    """Read the gbk csv. Blank cells become NaN and numeric columns become numbers."""
    df = pd.read_csv(path, encoding="gbk", dtype=str)
    df = df.replace(r"^\s*$", np.nan, regex=True)
    numeric = df.columns.drop(TEXT_COLUMNS)
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df["Data"] = pd.to_datetime(df["Data"], format="%m/%d/%Y")
    groups = column_groups()
    missing = sorted(set(df.columns) - set(groups["column"]))
    if missing:
        raise ValueError(f"columns without a group: {missing}")
    return df


def who1999_label(fpg, pg2h, dmhis) -> np.ndarray:
    """Recompute pgclass3 from fasting and 2-hour glucose (WHO 1999)."""
    dm = (fpg >= 7.0) | (pg2h >= 11.1) | (dmhis == 1)
    pre = ((fpg >= 6.1) & (fpg < 7.0)) | ((pg2h >= 7.8) & (pg2h < 11.1))
    return np.where(dm, 2, np.where(pre, 1, 0))


# ---------------------------------------------------------------- stage 1: fixed rules
def prepare(raw: pd.DataFrame):
    """Apply the fixed rules. Returns (data, notes).

    data has NO, Data, y3 and every group A, B and C column (after recoding).
    notes lists what each rule changed.
    """
    groups = column_groups()
    notes = []
    df = raw[raw["DMhis"] == 0].copy().reset_index(drop=True)
    notes.append(f"screening population: {len(raw)} -> {len(df)} people (DMhis = 1 excluded)")

    # sex: dictionary says 0/1, data has 1/2; height and hemoglobin show 1 = male
    if not set(df["Gender"].dropna().unique()) <= {1, 2}:
        raise ValueError("Gender is expected to be coded 1/2")
    df["male"] = (df["Gender"] == 1).astype(int)

    # 9 = unknown -> missing, with one indicator for people who answered 9 on all history items
    all_9 = (df[HISTORY] == 9).all(axis=1)
    df["history_missing"] = all_9.astype(int)
    notes.append(f"history_missing: {int(all_9.sum())} people answered 9 on all {len(HISTORY)} history items")
    n9 = int((df[HISTORY + ["WeightLoss", "Cancer"]] == 9).sum().sum())
    for c in HISTORY + ["WeightLoss", "Cancer"]:
        df.loc[df[c] == 9, c] = np.nan
    notes.append(f"{n9} answers of 9 (unknown) in the history items, WeightLoss and Cancer set to missing")
    # WeightLoss is coded 1 = no, 2 = yes
    df["WeightLoss"] = df["WeightLoss"] - 1

    # structural blanks: flag columns that only hold 1 or blank, and questions only asked to smokers / drinkers
    for c in ["HypertenHis", "DyslipideHis"]:
        notes.append(f"{c}: {int(df[c].isna().sum())} blanks read as 0 (flag holds only 1 or blank)")
        df[c] = df[c].fillna(0)
    for col, gate in [("SmokingRange", "Smoking"), ("DrinkYears", "Drinking"), ("Drink50g", "Drinking")]:
        m = df[col].isna() & (df[gate] == 1)
        df.loc[m, col] = 0
        notes.append(f"{col}: {int(m.sum())} blanks of people with {gate} = 1 (never) set to 0")

    # implausible values -> missing
    rules = {
        "creatinine < 35 umol/l (SCRE and the GFR computed from it)": (df["SCRE"] < 35, ["SCRE", "GFR"]),
        "egfr > 200": (df["GFR"] > 200, ["GFR"]),
        "height < 120 cm (Height and BMI)": (df["Height"] < 120, ["Height", "BMI"]),
        "systolic <= diastolic pressure": (df["Bpsys"] <= df["Bpdia"], ["Bpsys", "Bpdia"]),
        "ldl > total cholesterol": (df["LDL"] > df["CHOL"], ["LDL", "CHOL"]),
    }
    for name, (mask, cols) in rules.items():
        df.loc[mask, cols] = np.nan
        notes.append(f"implausible, {name}: {int(mask.sum())} rows set to missing")

    keep = groups.loc[groups["group"].isin(["A", "B", "C"]), "column"].drop_duplicates().tolist()
    keep = [c for c in keep if c != "Gender"] + list(DERIVED)
    data = df[["NO", "Data"]].copy()
    data["y3"] = df["PGclass3"].astype(int)
    data = pd.concat([data, df[keep]], axis=1)
    notes.append(f"kept {len(keep)} feature columns from groups A, B and C; groups D to G dropped")
    return data, notes


def feature_settings(columns) -> dict:
    groups = column_groups().set_index("column")["group"].to_dict() | DERIVED
    group_of = {c: groups.get(c) for c in columns}
    a = [c for c in columns if group_of[c] == "A"]
    b = [c for c in columns if group_of[c] == "B"]
    c_ = [c for c in columns if group_of[c] == "C"]
    return {"f1": a, "f2": a + b, "f3": a + b + c_, "cdrs": CDRS_COLUMNS}


def add_targets(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["t1"] = data["y3"]
    data["t2"] = (data["y3"] == 2).astype(int)
    data["t3"] = (data["y3"] >= 1).astype(int)
    return data


def temporal_split(data: pd.DataFrame, dev_fraction=0.7) -> pd.Series:
    """First 70% of ids = development, last 30% = locked test. ids follow the survey date."""
    rho = data["NO"].rank().corr(data["Data"].rank())
    if rho < 0.9:
        raise ValueError(f"id order does not follow survey date (spearman {rho:.2f})")
    order = data["NO"].rank(method="first")
    return pd.Series(np.where(order <= int(len(data) * dev_fraction), "dev", "test"), index=data.index)


def make_folds(y, n_splits=5, n_repeats=3, seed=42) -> pd.DataFrame:
    """Stratified 5-fold x 3 assignment on the development set (stratified on y3). One row per (repeat, row)."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for i, (_, va) in enumerate(cv.split(np.zeros(len(y)), y)):
        rows.append(pd.DataFrame({"repeat": i // n_splits, "fold": i % n_splits, "row": va}))
    return pd.concat(rows).sort_values(["repeat", "row"]).reset_index(drop=True)


def fold_indices(folds: pd.DataFrame, n_rows: int):
    """List of dicts (repeat, fold, train, val) from the saved fold table."""
    out = []
    for (r, f), g in folds.groupby(["repeat", "fold"]):
        va = np.sort(g["row"].to_numpy())
        tr = np.setdiff1d(np.arange(n_rows), va)
        out.append({"repeat": int(r), "fold": int(f), "train": tr, "val": va})
    return out


def load_dev_test():
    """Load the prepared data written by notebook 02. Returns (dev, test, settings, folds)."""
    import json
    data = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["Data"])
    settings = json.loads((PROCESSED / "feature_settings.json").read_text())
    dev = data[data["split"] == "dev"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    folds = fold_indices(pd.read_csv(PROCESSED / "cv_folds.csv"), len(dev))
    return dev, test, settings, folds


# ---------------------------------------------------------------- stage 2: fitted per fold
class Cleaner(TransformerMixin, BaseEstimator):
    """Steps that learn from data. Fit on the training fold only.

    order: drop white-cell counts (keep percentages) -> drop columns over max_missing -> drop binary columns with
    fewer than min_minority cases -> keep one of each pair with |spearman| >= corr -> log1p skewed columns ->
    impute (median, mode for binary) when impute=True.
    """

    def __init__(self, impute=True, max_missing=0.5, min_minority=10, corr=0.95, skew=2.0, wbc="percent"):
        self.impute = impute
        self.max_missing = max_missing
        self.min_minority = min_minority
        self.corr = corr
        self.skew = skew
        self.wbc = wbc

    def fit(self, x: pd.DataFrame, y=None):
        x = x.copy()
        self.dropped_ = {}
        if self.wbc == "percent":
            for c in WBC_COUNTS:
                if c in x:
                    self.dropped_[c] = "white-cell count (percentage kept)"
        x = x.drop(columns=list(self.dropped_))

        miss = x.isna().mean()
        for c in miss.index[miss > self.max_missing]:
            self.dropped_[c] = f"{miss[c]:.0%} missing"
        x = x.drop(columns=[c for c in self.dropped_ if c in x])

        for c in x.columns:
            v = x[c].dropna()
            if v.nunique() <= 2:
                minority = int(v.value_counts().min()) if v.nunique() == 2 else 0
                if minority < self.min_minority:
                    self.dropped_[c] = f"binary with {minority} minority cases"
        x = x.drop(columns=[c for c in self.dropped_ if c in x])

        rho = x.corr(method="spearman", min_periods=100).abs()
        upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1))
        for c in upper.columns:
            for other in upper.index[upper[c] >= self.corr]:
                if other in self.dropped_ or c in self.dropped_:
                    continue
                drop = c if x[c].isna().mean() > x[other].isna().mean() else other
                keep = other if drop == c else c
                self.dropped_[drop] = f"|rho| = {upper.loc[other, c]:.3f} with {keep}"
        x = x.drop(columns=[c for c in self.dropped_ if c in x])

        self.columns_ = list(x.columns)
        self.log_columns_ = [c for c in x.columns if x[c].nunique() > 10 and x[c].min() >= 0 and x[c].skew() > self.skew]
        x[self.log_columns_] = np.log1p(x[self.log_columns_])
        self.binary_ = [c for c in x.columns if x[c].dropna().nunique() <= 2]
        self.fill_ = {c: (x[c].mode().iloc[0] if c in self.binary_ else x[c].median()) for c in x.columns}
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x[self.columns_].copy()
        x[self.log_columns_] = np.log1p(x[self.log_columns_].clip(lower=0))
        if self.impute:
            x = x.fillna(self.fill_)
        return x

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)
