"""NHANES 2005-2016 OGTT subsample as a second dataset, prepared like the main one.

Population: adults (18+) of the morning fasting subsample with a completed OGTT, not pregnant, no self-reported
diabetes diagnosis. Label: WHO 1999 from fasting and 2-hour plasma glucose (`data.who1999_label`), each cycle on its
own measured values. Columns get the same groups as the main dataset:

    A  non-lab: demographics, anthropometry, blood pressure, smoking, alcohol, family history, medical history
    B  routine labs without glucose: biochemistry profile, blood count, lipids, urine albumin and creatinine
    C  glycemic tests outside the label rule: HbA1c, fasting insulin
    D  never used: everything derived from glucose or from an earlier glucose test (see FORBIDDEN)

Raw XPT files are downloaded once from the CDC into data/raw/nhanes/ (git-ignored, public domain).
"""
import json
import urllib.request

import numpy as np
import pandas as pd

from . import data as D

RAW_DIR = D.ROOT / "data" / "raw" / "nhanes"
OUT_PATH = D.PROCESSED / "nhanes.csv"
SETTINGS_PATH = D.PROCESSED / "nhanes_feature_settings.json"
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}_{suffix}.xpt"
CYCLES = {"D": 2005, "E": 2007, "F": 2009, "G": 2011, "H": 2013, "I": 2015}
CYCLE_LABEL = {s: f"{y}-{y + 1}" for s, y in CYCLES.items()}
FILES = ["DEMO", "OGTT", "GLU", "INS", "GHB", "BMX", "BPX", "DIQ", "MCQ", "SMQ", "ALQ", "BPQ",
         "BIOPRO", "CBC", "HDL", "TCHOL", "TRIGLY", "ALB_CR"]
OPTIONAL = {"INS"}                                       # separate insulin file only from 2013; before, LBXIN is in GLU

# (feature, source column, group, description). Numeric unless listed in YES_NO.
COLUMNS = [
    # A: non-lab
    ("age", "RIDAGEYR", "A", "age in years"),
    ("male", "RIAGENDR", "A", "1 = male"),
    ("race_mexican", "RIDRETH1", "A", "Mexican American"),
    ("race_other_hispanic", "RIDRETH1", "A", "other Hispanic"),
    ("race_black", "RIDRETH1", "A", "non-Hispanic Black"),
    ("race_other", "RIDRETH1", "A", "other race or multiracial (reference: non-Hispanic White)"),
    ("income_poverty_ratio", "INDFMPIR", "A", "family income to poverty ratio"),
    ("weight", "BMXWT", "A", "weight, kg"),
    ("height", "BMXHT", "A", "standing height, cm"),
    ("bmi", "BMXBMI", "A", "body mass index, kg/m2"),
    ("waist", "BMXWAIST", "A", "waist circumference, cm"),
    ("leg_length", "BMXLEG", "A", "upper leg length, cm"),
    ("arm_length", "BMXARML", "A", "upper arm length, cm"),
    ("arm_circumference", "BMXARMC", "A", "arm circumference, cm"),
    ("sbp", "BPXSY1-4", "A", "systolic blood pressure, mean of readings, mmHg"),
    ("dbp", "BPXDI1-4", "A", "diastolic blood pressure, mean of non-zero readings, mmHg"),
    ("pulse", "BPXPLS", "A", "60-second pulse"),
    ("smoked_100", "SMQ020", "A", "smoked at least 100 cigarettes in life"),
    ("smoker_now", "SMQ040", "A", "smokes every day or some days (0 if never smoked)"),
    ("drinker", "ALQ101", "A", "at least 12 alcoholic drinks in the past year"),
    ("drinks_per_day", "ALQ130", "A", "average drinks per drinking day, past year (0 if not a drinker)"),
    ("family_diabetes", "MCQ300C", "A", "close relative with diabetes"),
    ("hypertension_history", "BPQ020", "A", "ever told high blood pressure"),
    ("cholesterol_history", "BPQ080", "A", "ever told high cholesterol"),
    ("heart_failure", "MCQ160B", "A", "ever told congestive heart failure"),
    ("coronary_disease", "MCQ160C", "A", "ever told coronary heart disease"),
    ("angina", "MCQ160D", "A", "ever told angina"),
    ("heart_attack", "MCQ160E", "A", "ever told heart attack"),
    ("stroke", "MCQ160F", "A", "ever told stroke"),
    ("cancer", "MCQ220", "A", "ever told cancer"),
    # B: routine labs (conventional units), no glucose
    ("albumin", "LBXSAL", "B", "albumin, g/dL"),
    ("alt", "LBXSATSI", "B", "alanine aminotransferase, U/L"),
    ("ast", "LBXSASSI", "B", "aspartate aminotransferase, U/L"),
    ("alp", "LBXSAPSI", "B", "alkaline phosphatase, U/L"),
    ("ggt", "LBXSGTSI", "B", "gamma glutamyl transferase, U/L"),
    ("ldh", "LBXSLDSI", "B", "lactate dehydrogenase, U/L"),
    ("total_bilirubin", "LBXSTB", "B", "total bilirubin, mg/dL"),
    ("total_protein", "LBXSTP", "B", "total protein, g/dL"),
    ("globulin", "LBXSGB", "B", "globulin, g/dL"),
    ("bun", "LBXSBU", "B", "blood urea nitrogen, mg/dL"),
    ("creatinine", "LBXSCR", "B", "serum creatinine, mg/dL"),
    ("uric_acid", "LBXSUA", "B", "uric acid, mg/dL"),
    ("calcium", "LBXSCA", "B", "total calcium, mg/dL"),
    ("phosphorus", "LBXSPH", "B", "phosphorus, mg/dL"),
    ("iron", "LBXSIR", "B", "iron, ug/dL"),
    ("sodium", "LBXSNASI", "B", "sodium, mmol/L"),
    ("potassium", "LBXSKSI", "B", "potassium, mmol/L"),
    ("chloride", "LBXSCLSI", "B", "chloride, mmol/L"),
    ("bicarbonate", "LBXSC3SI", "B", "bicarbonate, mmol/L"),
    ("cpk", "LBXSCK", "B", "creatine phosphokinase, U/L (2011 onwards)"),
    ("total_cholesterol", "LBXTC", "B", "total cholesterol, mg/dL"),
    ("hdl", "LBDHDD", "B", "HDL cholesterol, mg/dL"),
    ("ldl", "LBDLDL", "B", "LDL cholesterol (Friedewald), mg/dL"),
    ("triglycerides", "LBXTR", "B", "fasting triglycerides, mg/dL"),
    ("wbc", "LBXWBCSI", "B", "white blood cells, 1000 cells/uL"),
    ("lymph_pct", "LBXLYPCT", "B", "lymphocytes, %"),
    ("mono_pct", "LBXMOPCT", "B", "monocytes, %"),
    ("neut_pct", "LBXNEPCT", "B", "segmented neutrophils, %"),
    ("eos_pct", "LBXEOPCT", "B", "eosinophils, %"),
    ("baso_pct", "LBXBAPCT", "B", "basophils, %"),
    ("rbc", "LBXRBCSI", "B", "red blood cells, million cells/uL"),
    ("hgb", "LBXHGB", "B", "hemoglobin, g/dL"),
    ("hct", "LBXHCT", "B", "hematocrit, %"),
    ("mcv", "LBXMCVSI", "B", "mean cell volume, fL"),
    ("mch", "LBXMCHSI", "B", "mean cell hemoglobin, pg"),
    ("mchc", "LBXMC", "B", "mean cell hemoglobin concentration, g/dL"),
    ("rdw", "LBXRDW", "B", "red cell distribution width, %"),
    ("platelets", "LBXPLTSI", "B", "platelets, 1000 cells/uL"),
    ("mpv", "LBXMPSI", "B", "mean platelet volume, fL"),
    ("urine_albumin", "URXUMA", "B", "urine albumin, ug/mL"),
    ("urine_creatinine", "URXUCR", "B", "urine creatinine, mg/dL"),
    ("uacr", "URXUMA/URXUCR", "B", "urine albumin to creatinine ratio, mg/g"),
    # C: glycemic, outside the label rule
    ("hba1c", "LBXGH", "C", "glycohemoglobin, %"),
    ("fasting_insulin", "LBXIN", "C", "fasting insulin, uU/mL"),
]
YES_NO = ["SMQ020", "ALQ101", "MCQ300C", "BPQ020", "BPQ080", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E",
          "MCQ160F", "MCQ220"]
FORBIDDEN = {
    "LBXGLU / LBDGLUSI": "fasting plasma glucose (label input)",
    "LBXGLT / LBDGLTSI": "2-hour OGTT glucose (label input)",
    "LBXSGL / LBDSGLSI": "serum glucose in the biochemistry profile",
    "LBXSOSSI": "osmolality, calculated from glucose",
    "DIQ010 = 3, DIQ160": "told borderline diabetes or prediabetes (result of an earlier glucose test)",
    "DIQ050, DIQ070": "insulin or diabetes pills",
}
META = ["SEQN", "cycle", "survey_years", "weight_ogtt", "fpg", "pg2h"]


# ---------------------------------------------------------------- download and merge
def download(cycles=CYCLES, raw_dir=RAW_DIR, verbose=True):
    """Fetch every needed XPT file once. Returns the number of files downloaded."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for suffix, year in cycles.items():
        for f in FILES:
            path = raw_dir / f"{f}_{suffix}.xpt"
            if path.exists():
                continue
            req = urllib.request.Request(URL.format(year=year, file=f, suffix=suffix),
                                         headers={"User-Agent": "Mozilla/5.0"})
            try:
                body = urllib.request.urlopen(req, timeout=120).read()
            except urllib.error.HTTPError as e:
                if e.code == 404 and f in OPTIONAL:
                    continue
                raise
            if not body.startswith(b"HEADER"):
                raise ValueError(f"{path.name}: not an XPT file")
            path.write_bytes(body)
            n += 1
    if verbose:
        print(f"downloaded {n} files into {raw_dir}")
    return n


def _read(path):
    d = pd.read_sas(path, format="xport")
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num].abs() < 1e-30, 0.0)    # XPT stores 0 as 5.4e-79
    return d


def load_cycle(suffix, raw_dir=RAW_DIR) -> pd.DataFrame:
    """OGTT file merged with every other file of one cycle on SEQN (left join, OGTT subsample only)."""
    frames, seen = [], set()
    for f in ["OGTT"] + [f for f in FILES if f != "OGTT"]:
        path = raw_dir / f"{f}_{suffix}.xpt"
        if not path.exists():
            continue
        d = _read(path).drop_duplicates("SEQN").set_index("SEQN")
        d = d[[c for c in d.columns if c not in seen]]
        seen |= set(d.columns)
        frames.append(d)
    out = pd.concat(frames, axis=1, join="outer").loc[frames[0].index].copy()
    out.insert(0, "cycle", suffix)
    return out.reset_index()


def load_raw(cycles=CYCLES, raw_dir=RAW_DIR) -> pd.DataFrame:
    download(cycles, raw_dir, verbose=False)
    return pd.concat([load_cycle(s, raw_dir) for s in cycles], ignore_index=True)


# ---------------------------------------------------------------- fixed rules
def _yes_no(s):
    return s.map({1.0: 1.0, 2.0: 0.0})                   # 7 refused, 9 don't know -> NaN


def _mean_reading(raw, prefix, zero_is_missing):
    cols = [f"{prefix}{i}" for i in range(1, 5) if f"{prefix}{i}" in raw]
    v = raw[cols]
    if zero_is_missing:
        v = v.mask(v == 0)
    return v.mean(axis=1)


def prepare(raw: pd.DataFrame):
    """Apply population filter and fixed recoding. Returns (data, notes).

    data has META, y3, t1/t2/t3 and every group A, B and C feature.
    """
    notes = [f"OGTT subsample, cycles {', '.join(CYCLE_LABEL[s] for s in raw['cycle'].unique())}: {len(raw)} people"]
    keep = raw["LBXGLT"].notna() & raw["LBXGLU"].notna()
    notes.append(f"completed OGTT with fasting glucose: {keep.sum()}")
    keep &= raw["RIDAGEYR"] >= 18
    notes.append(f"age 18 or older: {keep.sum()}")
    keep &= raw["RIDEXPRG"] != 1
    notes.append(f"not pregnant: {keep.sum()}")
    pills = raw["DIQ070"].fillna(raw["DID070"]) if "DID070" in raw else raw["DIQ070"]   # DID070 in 2005-2008
    diagnosed = (raw["DIQ010"] == 1) | (raw["DIQ050"] == 1) | (pills == 1)
    keep &= ~diagnosed
    notes.append(f"no diabetes diagnosis, insulin or pills (like DMhis = 1 in the main data): {keep.sum()}")
    r = raw[keep].reset_index(drop=True)

    x = pd.DataFrame({"SEQN": r["SEQN"].astype(int), "cycle": r["cycle"],
                      "survey_years": r["cycle"].map(CYCLE_LABEL), "weight_ogtt": r["WTSOG2YR"],
                      "fpg": r["LBDGLUSI"], "pg2h": r["LBDGLTSI"]})
    for name, src, group, _ in COLUMNS:
        if src in YES_NO:
            x[name] = _yes_no(r[src])
        elif src in r:
            x[name] = r[src]
    x["male"] = (r["RIAGENDR"] == 1).astype(float)
    for name, code in [("race_mexican", 1), ("race_other_hispanic", 2), ("race_black", 4), ("race_other", 5)]:
        x[name] = (r["RIDRETH1"] == code).astype(float)
    x["sbp"] = _mean_reading(r, "BPXSY", zero_is_missing=True)
    x["dbp"] = _mean_reading(r, "BPXDI", zero_is_missing=True)
    smoked = _yes_no(r["SMQ020"])
    x["smoker_now"] = np.where(smoked == 0, 0.0, r["SMQ040"].map({1.0: 1.0, 2.0: 1.0, 3.0: 0.0}))
    drinks = r["ALQ130"].where(r["ALQ130"] < 777)
    x["drinks_per_day"] = np.where(x["drinker"] == 0, 0.0, drinks)
    x["uacr"] = r["URXUMA"] / r["URXUCR"] * 100
    notes.append("7 / 9 / 777 / 999 codes -> missing; zero blood pressure readings -> missing; "
                 "smoker_now = 0 and drinks_per_day = 0 when the screening question was no")

    x["y3"] = D.who1999_label(x["fpg"], x["pg2h"], 0)
    x = D.add_targets(x)
    counts = x["y3"].value_counts().sort_index()
    notes.append("WHO 1999 label: " + ", ".join(f"{D.CLASS_NAMES[k]} {v}" for k, v in counts.items()))
    order = META + ["y3", "t1", "t2", "t3"] + [c[0] for c in COLUMNS]
    return x[order], notes


def column_groups() -> pd.DataFrame:
    rows = [{"column": n, "source": s, "group": g, "description": d} for n, s, g, d in COLUMNS]
    rows += [{"column": c, "source": c, "group": "meta", "description": "id / survey / label input, not a feature"}
             for c in META]
    rows += [{"column": c, "source": c, "group": "D", "description": d} for c, d in FORBIDDEN.items()]
    return pd.DataFrame(rows)


def feature_settings() -> dict:
    a = [n for n, _, g, _ in COLUMNS if g == "A"]
    b = [n for n, _, g, _ in COLUMNS if g == "B"]
    c = [n for n, _, g, _ in COLUMNS if g == "C"]
    return {"f1": a, "f2": a + b, "f3": a + b + c}


# ---------------------------------------------------------------- splits and saving
def cycle_split(data: pd.DataFrame, test_cycles=("H", "I")) -> pd.Series:
    """Temporal split: 2005-2012 = development, 2013-2016 = test (same idea as the main dataset)."""
    return pd.Series(np.where(data["cycle"].isin(test_cycles), "test", "dev"), index=data.index, name="split")


def build(save=True):
    """Download, prepare, add the cycle split and save to data/processed/. Returns (data, notes)."""
    data, notes = prepare(load_raw())
    data.insert(len(META), "split", cycle_split(data))
    notes.append("split: " + ", ".join(f"{k} {v}" for k, v in data["split"].value_counts().items()))
    if save:
        D.PROCESSED.mkdir(parents=True, exist_ok=True)
        data.to_csv(OUT_PATH, index=False)
        SETTINGS_PATH.write_text(json.dumps(feature_settings(), indent=1))
        print("saved", OUT_PATH.name, SETTINGS_PATH.name)
    return data, notes


CDRS_ALIASES = {"Age": "age", "BMI": "bmi", "waist1": "waist", "Bpsys": "sbp", "DMfamilyHistory": "family_diabetes"}


def load(split=None):
    """Read the saved dataset. split = None (all), 'dev' or 'test'. Returns (data, settings).

    Adds NO (= SEQN, the id column the cv runner expects) and the main dataset's names for the six CDRS inputs, so
    `settings["cdrs"]` works with `modeling.CDRS` unchanged.
    """
    data = pd.read_csv(OUT_PATH, dtype={"cycle": str})
    if split is not None:
        data = data[data["split"] == split].reset_index(drop=True)
    data = data.assign(NO=data["SEQN"], **{k: data[v] for k, v in CDRS_ALIASES.items()})
    settings = json.loads(SETTINGS_PATH.read_text()) | {"cdrs": D.CDRS_COLUMNS}
    return data, settings
