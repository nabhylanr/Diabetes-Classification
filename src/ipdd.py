"""Iraqi diabetes dataset (Rashid, Mendeley Data 2020) as a further dataset, prepared like NHANES.

Source: "Diabetes Dataset", https://doi.org/10.17632/wj9rwkp9c2.1 (CC BY 4.0). 1,000 patient records from the Medical
City Hospital laboratory and the Al-Kindy Teaching Hospital diabetes centre, Baghdad. Classes N (non-diabetic),
P (predicted diabetic) and Y (diabetic).

Leakage: N and P are defined by HbA1c (every N has HbA1c < 5.7%, every P 5.7 to 6.4%), so HbA1c is label-defining and
belongs to group D, and f3 does not exist. Y also contains people with HbA1c < 6.5%, most likely treated patients, so
this is a hospital population with known diabetes, not a screening population.

    A  non-lab: age, sex, BMI
    B  routine labs without glucose: urea, creatinine, lipids
    D  never used: HbA1c (label input)

Records: rows that repeat another row on every clinical value and the class (only the ID differs, 174 rows after
the sex and class codes are made uniform) are dropped.
No_Pation is not a person id (rows sharing it differ in sex and age), so it is not used for deduplication.
Split: no date or site, so a stratified random 70 / 30 split (internal validation only).

The raw csv is read from data/raw/ipdd/ (git-ignored); copy it there from the Mendeley download.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import data as D

RAW_PATH = D.ROOT / "data" / "raw" / "ipdd" / "Dataset_of_Diabetes.csv"
OUT_PATH = D.PROCESSED / "ipdd.csv"
SETTINGS_PATH = D.PROCESSED / "ipdd_feature_settings.json"
SEED = 42
TASKS = ["t1", "t2", "t3"]
TASK_NAMES = {"t1": "three-class (N / P / Y)", "t2": "Y vs not Y", "t3": "P or Y vs N"}
CLASS_CODES = {"N": 0, "P": 1, "Y": 2}

# (feature, source column, group, description)
COLUMNS = [
    ("age", "AGE", "A", "age in years"),
    ("male", "Gender", "A", "1 = male"),
    ("bmi", "BMI", "A", "body mass index, kg/m2"),
    ("urea", "Urea", "B", "urea, mmol/l"),
    ("creatinine", "Cr", "B", "creatinine, umol/l"),
    ("total_cholesterol", "Chol", "B", "total cholesterol, mmol/l"),
    ("triglycerides", "TG", "B", "triglycerides, mmol/l"),
    ("hdl", "HDL", "B", "HDL cholesterol, mmol/l"),
    ("ldl", "LDL", "B", "LDL cholesterol, mmol/l"),
    ("vldl", "VLDL", "B", "VLDL cholesterol, mmol/l"),
]
FORBIDDEN = {"HbA1c": "glycated haemoglobin (defines N and P)"}
META = ["NO", "source_id", "No_Pation"]


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; copy Dataset_of_Diabetes.csv from the Mendeley download")
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    return raw


def prepare(raw: pd.DataFrame):
    """Clean codes, drop repeated records, build the labels. Returns (data, notes)."""
    notes = [f"Iraqi diabetes dataset: {len(raw)} rows"]
    raw = raw.copy()
    raw["Gender"] = raw["Gender"].astype(str).str.strip().str.upper()
    raw["CLASS"] = raw["CLASS"].astype(str).str.strip().str.upper()
    if not set(raw["CLASS"]) <= set(CLASS_CODES):
        raise ValueError(f"unexpected classes: {sorted(set(raw['CLASS']))}")

    clinical = [c for c in raw.columns if c not in ("ID", "No_Pation")]
    dup = raw.duplicated(subset=clinical, keep="first")
    r = raw[~dup].reset_index(drop=True)
    notes.append(f"repeated records (same values on every clinical column and the class): {int(dup.sum())} dropped "
                 f"-> {len(r)} people")

    x = pd.DataFrame({"NO": np.arange(len(r)), "source_id": r["ID"], "No_Pation": r["No_Pation"]})
    for name, src, _, _ in COLUMNS:
        x[name] = pd.to_numeric(r[src], errors="coerce")
    x["male"] = (r["Gender"] == "M").astype(float)

    x["y3"] = r["CLASS"].map(CLASS_CODES).astype(int)
    x = D.add_targets(x)
    hba1c = pd.to_numeric(r["HbA1c"], errors="coerce")
    rule = np.where(hba1c >= 6.5, 2, np.where(hba1c >= 5.7, 1, 0))
    notes.append(f"label vs HbA1c rule (< 5.7 / 5.7-6.4 / >= 6.5): {int((rule == x['y3']).sum())} of {len(x)} agree; "
                 f"class Y with HbA1c < 6.5: {int(((x['y3'] == 2) & (hba1c < 6.5)).sum())}")
    counts = x["y3"].value_counts().sort_index()
    notes.append("classes: " + ", ".join(f"{k} {counts.get(v, 0)}" for k, v in CLASS_CODES.items()))
    return x[META + ["y3", "t1", "t2", "t3"] + [c[0] for c in COLUMNS]], notes


def random_split(data: pd.DataFrame, test_size=0.3, seed=SEED) -> pd.Series:
    """Stratified random split (no date or site available)."""
    _, te = train_test_split(data.index, test_size=test_size, random_state=seed, stratify=data["y3"])
    out = pd.Series("dev", index=data.index, name="split")
    out[te] = "test"
    return out


def column_groups() -> pd.DataFrame:
    rows = [{"column": n, "source": s, "group": g, "description": d} for n, s, g, d in COLUMNS]
    rows += [{"column": c, "source": c, "group": "meta", "description": "row id / source ids, not a feature"}
             for c in META]
    rows += [{"column": c, "source": c, "group": "D", "description": d} for c, d in FORBIDDEN.items()]
    return pd.DataFrame(rows)


def feature_settings() -> dict:
    a = [n for n, _, g, _ in COLUMNS if g == "A"]
    b = [n for n, _, g, _ in COLUMNS if g == "B"]
    return {"f1": a, "f2": a + b}


def build(save=True):
    """Read, prepare, split and save to data/processed/. Returns (data, notes)."""
    data, notes = prepare(load_raw())
    data.insert(len(META), "split", random_split(data))
    notes.append("split: " + ", ".join(f"{k} {v}" for k, v in data["split"].value_counts().items()))
    if save:
        D.PROCESSED.mkdir(parents=True, exist_ok=True)
        data.to_csv(OUT_PATH, index=False)
        SETTINGS_PATH.write_text(json.dumps(feature_settings(), indent=1))
        print("saved", OUT_PATH.name, SETTINGS_PATH.name)
    return data, notes


def load(split=None):
    """Read the saved dataset. split = None (all), 'dev' or 'test'. Returns (data, settings)."""
    data = pd.read_csv(OUT_PATH)
    if split is not None:
        data = data[data["split"] == split].reset_index(drop=True)
    return data, json.loads(SETTINGS_PATH.read_text())
