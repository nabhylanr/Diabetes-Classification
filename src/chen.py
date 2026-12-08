"""Rich Healthcare check-up data (Chen et al., Dryad 2018) as a further dataset, prepared like NHANES.

Source: "Data from: Association of body mass index and age with incident diabetes in Chinese adults: a
population-based cohort study", https://doi.org/10.5061/dryad.ft8750v (CC0). 211,833 adults from 32 sites in 11 Chinese
cities, health checks 2010 to 2016, free of diabetes at baseline.

Tasks: people with diabetes were excluded at baseline (every baseline FPG is below 7.0 mmol/l) and there is no OGTT.
t3 is impaired fasting glucose at baseline (WHO 1999, FPG 6.1 to 6.9) vs normal fasting glucose. t1 and t2 are forced
from the follow-up, so they predict future diabetes and are not the same question as in the other datasets:

    y3 / t1  0 = normal fasting glucose at baseline and no diabetes during follow-up
             1 = IFG at baseline and no diabetes during follow-up
             2 = diabetes during follow-up (FPG >= 7.0 or self-report, any time, follow-up 2 to 7.6 years)
    t2       diabetes during follow-up vs not
    t3       IFG at baseline vs normal, whatever happens later (unchanged)

People with a short follow-up count as "no diabetes" when no diagnosis was seen. The follow-up columns only build the
labels and are never features. Columns get the same groups as the main dataset:

    A  non-lab: age, sex, height, weight, BMI, blood pressure, family history of diabetes, smoking, drinking
    B  routine labs without glucose: lipids, ALT, AST, BUN, creatinine
    C  none (no HbA1c or insulin), so f3 does not exist
    D  never used as features: baseline FPG and every follow-up outcome (see FORBIDDEN); they only build labels

Split: by site. Sites with code >= 8 (about 30% of people) are the locked test block, the rest is development. The
rule uses only the site codes, not the outcome. Both blocks are used in full (DEV_N = None). Setting DEV_N to a number
subsamples the development block once (stratified on label and site); the test block always stays complete.

The raw xlsx is read from data/raw/chen/ (git-ignored); copy it there from the Dryad download.
"""
import json

import numpy as np
import pandas as pd

from . import data as D

RAW_PATH = D.ROOT / "data" / "raw" / "chen" / "RC_Health_Care_Data-20180820.xlsx"
OUT_PATH = D.PROCESSED / "chen.csv.gz"
SETTINGS_PATH = D.PROCESSED / "chen_feature_settings.json"
TEST_SITES_FROM = 8                    # site code >= 8 -> test block
DEV_N = None                           # None = whole development block; a number = stratified subsample
SEED = 42
TASKS = ["t1", "t2", "t3"]
TASK_NAMES = {"t1": "three-class (normal / IFG / diabetes during follow-up)",
              "t2": "diabetes during follow-up vs not", "t3": "IFG vs normal fasting glucose (baseline)"}

# (feature, source column, group, description)
COLUMNS = [
    # A: non-lab
    ("age", "Age (y)", "A", "age in years"),
    ("male", "Gender(1, male; 2, female)", "A", "1 = male"),
    ("height", "height(cm)", "A", "height, cm"),
    ("weight", "weight(kg)", "A", "weight, kg"),
    ("bmi", "BMI(kg/m2)", "A", "body mass index, kg/m2"),
    ("sbp", "SBP(mmHg)", "A", "systolic blood pressure, mmHg"),
    ("dbp", "DBP(mmHg)", "A", "diastolic blood pressure, mmHg"),
    ("family_diabetes", "family histroy of diabetes(1,Yes;0,No)", "A", "family history of diabetes"),
    ("smoker_now", "smoking status(1,current smoker;2, ever smoker;3,never smoker)", "A",
     "current smoker (0 = ever or never)"),
    ("drinker_now", "drinking status(1,current drinker;2, ever drinker;3,never drinker)", "A",
     "current drinker (0 = ever or never)"),
    # B: routine labs, no glucose
    ("total_cholesterol", "Cholesterol(mmol/L)", "B", "total cholesterol, mmol/l"),
    ("triglycerides", "Triglyceride(mmol/L)", "B", "triglycerides, mmol/l"),
    ("hdl", "HDL-c(mmol/L)", "B", "HDL cholesterol, mmol/l"),
    ("ldl", "LDL(mmol/L)", "B", "LDL cholesterol, mmol/l"),
    ("alt", "ALT(U/L)", "B", "alanine aminotransferase, U/l"),
    ("ast", "AST(U/L)", "B", "aspartate aminotransferase, U/l"),
    ("bun", "BUN(mmol/L)", "B", "blood urea nitrogen, mmol/l"),
    ("creatinine", "CCR(umol/L)", "B", "serum creatinine, umol/l"),
]
FORBIDDEN = {
    "FPG (mmol/L)": "baseline fasting plasma glucose (label input)",
    "FPG of final visit(mmol/L)": "follow-up glucose (outcome)",
    "Diabetes diagnosed during followup（1,Yes）": "follow-up diagnosis (outcome)",
    "censor of diabetes at followup(1, Yes; 0, No)": "incident diabetes (outcome)",
    "year of followup": "follow-up time (outcome)",
}
META = ["id", "site", "fpg"]


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; copy RC_Health_Care_Data-20180820.xlsx from the Dryad download")
    raw = pd.read_excel(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    return raw


def prepare(raw: pd.DataFrame):
    """Fixed recoding and the IFG label. Returns (data, notes)."""
    notes = [f"Rich Healthcare check-up data: {len(raw)} people, {raw['site'].nunique()} site codes"]
    x = pd.DataFrame({"id": raw["id"].astype(int), "site": raw["site"].astype(int), "fpg": raw["FPG (mmol/L)"]})
    for name, src, _, _ in COLUMNS:
        x[name] = pd.to_numeric(raw[src], errors="coerce")
    x["male"] = (raw["Gender(1, male; 2, female)"] == 1).astype(float)
    for name, src in [("smoker_now", COLUMNS[8][1]), ("drinker_now", COLUMNS[9][1])]:
        x[name] = raw[src].map({1: 1.0, 2: 0.0, 3: 0.0})
    notes.append("smoking and drinking status: 1 (current) -> 1, 2 (ever) or 3 (never) -> 0, blank -> missing")

    if (x["fpg"] >= 7.0).any():
        raise ValueError("baseline FPG >= 7.0 found; the source should exclude diabetes at baseline")
    ifg = D.who1999_label(x["fpg"], np.nan, 0)                 # 0 = normal fasting glucose, 1 = IFG (baseline)
    dm_later = raw["censor of diabetes at followup(1, Yes; 0, No)"].eq(1).to_numpy()
    x["y3"] = np.where(dm_later, 2, ifg)
    x["t1"] = x["y3"]
    x["t2"] = dm_later.astype(int)
    x["t3"] = (ifg >= 1).astype(int)
    notes.append(f"t3 (WHO 1999 fasting glucose only, baseline): normal {(x['t3'] == 0).sum()}, IFG {x['t3'].sum()}")
    c = x["y3"].value_counts().sort_index()
    notes.append(f"t1 (follow-up): normal and no diabetes {c.get(0, 0)}, IFG and no diabetes {c.get(1, 0)}, "
                 f"diabetes during follow-up {c.get(2, 0)}")
    return x[META + ["y3", "t1", "t2", "t3"] + [c[0] for c in COLUMNS]], notes


def site_split(data: pd.DataFrame) -> pd.Series:
    """Sites with code >= TEST_SITES_FROM -> test, the rest -> development."""
    return pd.Series(np.where(data["site"] >= TEST_SITES_FROM, "test", "dev"), index=data.index, name="split")


def subsample_dev(data: pd.DataFrame, n=DEV_N, seed=SEED) -> pd.Series:
    """True for the development people kept for modelling: all of them when n is None, else a stratified subsample."""
    from sklearn.model_selection import train_test_split
    dev = data.index[data["split"] == "dev"]
    if n is None:
        return pd.Series(data["split"] == "dev", index=data.index, name="in_dev_sample")
    strata = data.loc[dev, "t3"].astype(str) + "_" + data.loc[dev, "site"].astype(str)
    small = strata.map(strata.value_counts()) < 2                # strata of one cannot be split
    strata[small] = "rare"
    keep, _ = train_test_split(dev, train_size=n, random_state=seed, stratify=strata)
    out = pd.Series(False, index=data.index, name="in_dev_sample")
    out[keep] = True
    return out


def column_groups() -> pd.DataFrame:
    rows = [{"column": n, "source": s, "group": g, "description": d} for n, s, g, d in COLUMNS]
    rows += [{"column": c, "source": c, "group": "meta", "description": "id / site / label input, not a feature"}
             for c in META]
    rows += [{"column": c, "source": c, "group": "D", "description": d} for c, d in FORBIDDEN.items()]
    return pd.DataFrame(rows)


def feature_settings() -> dict:
    a = [n for n, _, g, _ in COLUMNS if g == "A"]
    b = [n for n, _, g, _ in COLUMNS if g == "B"]
    return {"f1": a, "f2": a + b}


def build(save=True):
    """Read, prepare, split by site, subsample the development block and save. Returns (data, notes)."""
    data, notes = prepare(load_raw())
    data.insert(len(META), "split", site_split(data))
    data.insert(len(META) + 1, "in_dev_sample", subsample_dev(data, n=DEV_N))
    for s in ["dev", "test"]:
        d = data[data["split"] == s]
        notes.append(f"{s}: {len(d)} people, sites {sorted(int(s) for s in d['site'].unique())}, IFG {d['t3'].mean():.1%}, diabetes later {d['t2'].mean():.1%}")
    kept = data[data["in_dev_sample"]]
    how = "whole development block" if DEV_N is None else "stratified subsample on label and site"
    notes.append(f"development used for modelling: {len(kept)} people ({how}), IFG {kept['t3'].mean():.1%}")
    if save:
        D.PROCESSED.mkdir(parents=True, exist_ok=True)
        data.to_csv(OUT_PATH, index=False)
        SETTINGS_PATH.write_text(json.dumps(feature_settings(), indent=1))
        print("saved", OUT_PATH.name, SETTINGS_PATH.name)
    return data, notes


def load(split=None):
    """Read the saved dataset. split = None (all), 'dev' (development used for modelling) or 'test' (whole test block).

    Adds NO (= id, the id column the cv runner expects). Returns (data, settings).
    """
    data = pd.read_csv(OUT_PATH)
    if split == "dev":
        data = data[data["in_dev_sample"]].reset_index(drop=True)
    elif split == "test":
        data = data[data["split"] == "test"].reset_index(drop=True)
    data = data.assign(NO=data["id"])
    return data, json.loads(SETTINGS_PATH.read_text())
