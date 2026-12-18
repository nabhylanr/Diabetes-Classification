"""Revision Part D (post hoc): cross-dataset evaluation Shanghai <-> NHANES.

Step 1 (this file, `mapping`): harmonise the features shared by both datasets, convert NHANES to the units of the
Shanghai data (SI), and check medians and ranges after conversion. Decisions are made from definitions and units
only, never from model performance. No model is trained here; training waits for approval of the mapping.

    .venv/Scripts/python.exe notebooks/13_revision_D_cross_dataset.py mapping
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling as M                      # first: sets up torch / OpenMP before xgboost loads
from src import data as D, evaluation as E, nhanes as N, revision as R

import joblib
import numpy as np
import pandas as pd

OUT = R.out_dir("D_cross_dataset")

# (shared name, set, Shanghai column, NHANES column, unit after harmonisation, NHANES factor, note)
# set: f1 = non-lab, f2 = adds routine non-glycemic labs. NHANES value * factor = harmonised (Shanghai, SI) value.
SHARED = [
    ("age", "f1", "Age", "age", "years", 1, "NHANES top-codes age at 80 (85 in 2005-2006)"),
    ("male", "f1", "male", "male", "1 = male", 1, ""),
    ("height", "f1", "Height", "height", "cm", 1, ""),
    ("weight", "f1", "Weight", "weight", "kg", 1, ""),
    ("bmi", "f1", "BMI", "bmi", "kg/m2", 1, ""),
    ("waist", "f1", "waist1", "waist", "cm", 1,
     "Shanghai waist1 ('classic' waist circumference, site not documented); NHANES BMXWAIST is measured just above "
     "the iliac crest, so the measurement site differs. Waist2 (umbilical) is not used"),
    ("sbp", "f1", "Bpsys", "sbp", "mmHg", 1, "Shanghai recorded in steps of 10 mmHg, NHANES mean of readings"),
    ("dbp", "f1", "Bpdia", "dbp", "mmHg", 1, "Shanghai recorded in steps of 10 mmHg, NHANES mean of readings"),
    ("pulse", "f1", "HR", "pulse", "beats/min", 1, ""),
    ("current_smoker", "f1", "Smoking in {2, 3}", "smoker_now", "1 = smokes occasionally or regularly", 1,
     "Shanghai occasionally/regularly vs NHANES some days/every day"),
    ("family_diabetes", "f1", "DMfamilyHistory", "family_diabetes", "1 = yes", 1,
     "Shanghai parent, sibling or child; NHANES close blood relative"),
    ("hypertension_history", "f1", "HypertenHis", "hypertension_history", "1 = yes", 1,
     "Shanghai blank read as 0 (flag column); NHANES 'ever told'"),
    ("cholesterol_history", "f1", "DyslipideHis", "cholesterol_history", "1 = yes", 1,
     "FLAG: Shanghai history of dyslipidaemia vs NHANES ever told high cholesterol"),
    ("heart_failure", "f1", "HF", "heart_failure", "1 = yes", 1, ""),
    ("angina", "f1", "Angina", "angina", "1 = yes", 1, ""),
    ("heart_attack", "f1", "MI", "heart_attack", "1 = yes", 1, ""),
    ("stroke", "f1", "CerebralHe or CerebralIn", "stroke", "1 = yes", 1,
     "Shanghai: 1 if haemorrhage or infarction, 0 if both 0, else missing"),
    # routine labs
    ("alt", "f2", "ALT", "alt", "U/L", 1, ""),
    ("ast", "f2", "AST", "ast", "U/L", 1, ""),
    ("ggt", "f2", "GGT", "ggt", "U/L", 1, ""),
    ("alp", "f2", "ALP", "alp", "U/L", 1, ""),
    ("total_bilirubin", "f2", "TBIL", "total_bilirubin", "umol/L", 17.1, "mg/dL -> umol/L"),
    ("total_protein", "f2", "TP", "total_protein", "g/L", 10, "g/dL -> g/L"),
    ("albumin", "f2", "ALB", "albumin", "g/L", 10, "g/dL -> g/L"),
    ("total_cholesterol", "f2", "CHOL", "total_cholesterol", "mmol/L", 0.02586, "mg/dL -> mmol/L"),
    ("triglycerides", "f2", "TG", "triglycerides", "mmol/L", 0.01129, "mg/dL -> mmol/L"),
    ("hdl", "f2", "HDL", "hdl", "mmol/L", 0.02586, "mg/dL -> mmol/L"),
    ("ldl", "f2", "LDL", "ldl", "mmol/L", 0.02586, "mg/dL -> mmol/L"),
    ("urea", "f2", "BUN", "bun", "mmol/L urea", 0.357, "NHANES urea nitrogen mg/dL -> urea mmol/L"),
    ("creatinine", "f2", "SCRE", "creatinine", "umol/L", 88.4, "mg/dL -> umol/L"),
    ("uric_acid", "f2", "SUA", "uric_acid", "umol/L", 59.48, "mg/dL -> umol/L"),
    ("urine_albumin", "f2", "UmALB", "urine_albumin", "mg/L", 1,
     "ug/mL = mg/L; Shanghai unit inferred from its HighUmALB flag (cut-off 30)"),
    ("wbc", "f2", "WBC", "wbc", "10^9/L", 1, "1000 cells/uL = 10^9/L"),
    ("lymph_pct", "f2", "LYMPH", "lymph_pct", "%", 1, ""),
    ("mono_pct", "f2", "MONO", "mono_pct", "%", 1, ""),
    ("neut_pct", "f2", "NEUT", "neut_pct", "%", 1, ""),
    ("eos_pct", "f2", "EO", "eos_pct", "%", 1, "Shanghai median about twice NHANES (population, not unit)"),
    ("baso_pct", "f2", "BASO", "baso_pct", "%", 1, ""),
    ("rbc", "f2", "RBC", "rbc", "10^12/L", 1, "million cells/uL = 10^12/L"),
    ("hgb", "f2", "HGB", "hgb", "g/L", 10, "g/dL -> g/L"),
    ("hct", "f2", "HCT", "hct", "%", 1, ""),
    ("mcv", "f2", "MCV", "mcv", "fL", 1, ""),
    ("mch", "f2", "MCH", "mch", "pg", 1, ""),
    ("mchc", "f2", "MCHC", "mchc", "g/L", 10, "g/dL -> g/L"),
    ("rdw", "f2", "RDWCV", "rdw", "%", 1, "RDW-CV"),
    ("platelets", "f2", "PLT", "platelets", "10^9/L", 1, "1000 cells/uL = 10^9/L"),
    ("mpv", "f2", "MPV", "mpv", "fL", 1, ""),
]

# Shanghai definition (Supplementary Table 1, data dictionary) and original unit with its basis. The dictionary gives
# no units; "cut-off" = unit fixed by a dictionary flag's cut-off, "range" = inferred from the observed range.
SH_INFO = {
    "Age": ("Age", "years", "range"), "male": ("Gender (1 = male, from Gender coded 1/2)", "0/1", "derived"),
    "Height": ("Height", "cm", "range"), "Weight": ("Weight", "kg", "range"), "BMI": ("Body mass index", "kg/m2", "range"),
    "waist1": ("Classic waist circumference", "cm", "range"), "Bpsys": ("Systolic blood pressure", "mmHg", "range"),
    "Bpdia": ("Diastolic blood pressure", "mmHg", "range"), "HR": ("Heart rate", "beats/min", "range"),
    "Smoking in {2, 3}": ("Smoking: 1 = no, 2 = occasionally, 3 = regularly", "code", "dictionary"),
    "DMfamilyHistory": ("Family history of diabetes (summary of father, mother, siblings, children)", "0/1", "dictionary"),
    "HypertenHis": ("History of hypertension", "0/1", "dictionary"),
    "DyslipideHis": ("History of dyslipidemia", "0/1", "dictionary"),
    "HF": ("History of heart failure", "0/1 (9 = unknown -> missing)", "dictionary"),
    "Angina": ("History of angina", "0/1 (9 = unknown -> missing)", "dictionary"),
    "MI": ("History of myocardial infarction", "0/1 (9 = unknown -> missing)", "dictionary"),
    "CerebralHe or CerebralIn": ("Intracerebral haemorrhage; cerebral infarction", "0/1 (9 = unknown -> missing)",
                                 "dictionary"),
    "ALT": ("Alanine aminotransferase", "U/L", "cut-off (ALTn 40)"),
    "AST": ("Aspartate aminotransferase", "U/L", "range"), "GGT": ("Gamma-glutamyl transferase", "U/L", "range"),
    "ALP": ("Alkaline phosphatase", "U/L", "range"), "TBIL": ("Total bilirubin", "umol/L", "cut-off (TBILn 17.1)"),
    "TP": ("Total protein", "g/L", "range"), "ALB": ("Albumin", "g/L", "range"),
    "CHOL": ("Total cholesterol", "mmol/L", "range"), "TG": ("Triglycerides", "mmol/L", "range (TGdis about 1.7)"),
    "HDL": ("High-density lipoprotein", "mmol/L", "cut-off (JCDHDLdis 1.04 mmol/L)"),
    "LDL": ("Low-density lipoprotein", "mmol/L", "range"), "BUN": ("Blood urea nitrogen (BUN)", "mmol/L (urea)", "range"),
    "SCRE": ("Serum creatinine", "umol/L", "cut-off (HighCr > 106)"),
    "SUA": ("Serum uric acid", "umol/L", "cut-off (HighUA 420 men / 360 women)"),
    "UmALB": ("Urine microalbumin", "mg/L", "cut-off (HighUmALB 30)"), "WBC": ("White blood cells", "10^9/L", "range"),
    "LYMPH": ("LYMPH%", "%", "dictionary"), "MONO": ("MONO%", "%", "dictionary"), "NEUT": ("NEUT%", "%", "dictionary"),
    "EO": ("EO%", "%", "dictionary"), "BASO": ("BASO%", "%", "dictionary"), "RBC": ("Red blood cells", "10^12/L", "range"),
    "HGB": ("Hemoglobin", "g/L", "cut-off (Hb4per 90/120/150)"), "HCT": ("Hematocrit", "%", "range"),
    "MCV": ("Mean corpuscular volume", "fL", "range"), "MCH": ("Mean corpuscular hemoglobin", "pg", "range"),
    "MCHC": ("Mean corpuscular hemoglobin concentration", "g/L", "range"), "RDWCV": ("RDW-CV", "%", "range"),
    "PLT": ("Platelets", "10^9/L", "range"), "MPV": ("Mean platelet volume", "fL", "range"),
}
# sensitivity analysis fixed before any Part D result: drop the four labs that drift over time in Shanghai
DRIFT = ["hdl", "albumin", "total_protein", "urea"]
# primary analysis drops the four self-reported items whose ascertainment is not comparable between the datasets
NONCOMPARABLE = ["family_diabetes", "hypertension_history", "cholesterol_history", "current_smoker",
                 "heart_failure", "angina", "heart_attack", "stroke"]      # all self-reported history: S2 only
AGE_CAP = 80                            # NHANES top-codes age at 80; applied to both datasets
WAIST = ["waist"]                       # no waist-derived feature (WHR, Waist2) is in the shared set

# columns of each dataset's own f2 that are not used, with the reason (decided from definitions / units only)
DROPPED = {
    "Shanghai": {
        "Waist2": "umbilical waist, no NHANES counterpart (waist1 used)",
        "hip": "not in the NHANES feature set", "WHR": "needs hip", "Fat": "body fat %, not in NHANES set",
        "leg": "thigh circumference (dictionary); NHANES has upper leg length, different measure",
        "SmokingRange": "years of smoking, no NHANES counterpart",
        "Drinking": "alcohol use, definitions do not match", "DrinkYears": "alcohol, definitions do not match",
        "Drink50g": "alcohol, definitions do not match", "Tea": "no NHANES counterpart",
        "Arrhythmia": "no NHANES counterpart", "PAD": "no NHANES counterpart", "Hyper16": "no NHANES counterpart",
        "Hyper13": "no NHANES counterpart", "Blind": "no NHANES counterpart", "TIA": "no NHANES counterpart",
        "CAP": "carotid artery disease, no NHANES counterpart", "Hypo14": "no NHANES counterpart",
        "RF": "no NHANES counterpart", "Amputation": "no NHANES counterpart", "WeightLoss": "no NHANES counterpart",
        "cataract": "no NHANES counterpart", "Cancer": "94% missing in Shanghai",
        "history_missing": "Shanghai-specific indicator",
        "CerebralHe": "combined into stroke", "CerebralIn": "combined into stroke",
        "ASTALT": "ratio of AST and ALT (both kept); not in NHANES f2",
        "FIB4": "derived (age, AST, ALT, platelets, all kept); not in NHANES f2",
        "GFR": "eGFR, formula not documented; not in NHANES f2 (creatinine kept)",
        "DBIL": "direct bilirubin, not in NHANES", "HbsAg": "not in NHANES set", "HCVAb": "not in NHANES set",
        "UCRE": "urine creatinine, unit uncertain (UMAUCR = 176.8 x UmALB / UCRE, matches no standard unit)",
        "UMAUCR": "computed from UCRE, whose unit is uncertain",
        "LC": "percentage of immature cells (dictionary), not in NHANES", "LCcount": "immature cells, not in NHANES",
        "ALY": "atypical lymphocytes %, not in NHANES", "ALYcount": "atypical lymphocytes, not in NHANES",
        "RDWSD": "RDW-SD, NHANES reports RDW-CV only", "PDW": "not in NHANES", "PCT": "plateletcrit, not in NHANES",
        "PLCR": "not in NHANES (and 78% missing)",
        "LYMPHcount": "absolute count; percentages used (as the Cleaner does)",
        "MONOcount": "absolute count; percentages used", "NEUTcount": "absolute count; percentages used",
        "EOcount": "absolute count; percentages used", "BASOcount": "absolute count; percentages used",
        "Smoking": "recoded to current_smoker", "Gender": "male used",
    },
    "NHANES": {
        "race_mexican": "race, not in Shanghai", "race_other_hispanic": "race, not in Shanghai",
        "race_black": "race, not in Shanghai", "race_other": "race, not in Shanghai",
        "income_poverty_ratio": "not in Shanghai", "leg_length": "upper leg length; Shanghai has thigh circumference",
        "arm_length": "not in Shanghai", "arm_circumference": "not in Shanghai",
        "smoked_100": "lifetime smoking, no Shanghai counterpart (current smoking used)",
        "drinker": "alcohol use, definitions do not match", "drinks_per_day": "alcohol, definitions do not match",
        "coronary_disease": "no Shanghai counterpart", "cancer": "Shanghai cancer 94% missing",
        "ldh": "not in Shanghai", "globulin": "Shanghai GLO dropped as TP - ALB duplicate; TP and ALB kept",
        "calcium": "not in Shanghai", "phosphorus": "not in Shanghai", "iron": "not in Shanghai",
        "sodium": "not in Shanghai", "potassium": "not in Shanghai", "chloride": "not in Shanghai",
        "bicarbonate": "not in Shanghai", "cpk": "not in Shanghai",
        "urine_creatinine": "Shanghai urine creatinine unit uncertain",
        "uacr": "Shanghai UMAUCR unit uncertain (built on UCRE)",
    },
}


def harmonise(ds, df):
    """Data frame of the shared features (harmonised names, Shanghai/SI units) for dataset ds."""
    out = pd.DataFrame(index=df.index)
    for name, _, sh, nh, _, factor, _ in SHARED:
        if ds == "Shanghai":
            if name == "current_smoker":
                out[name] = np.where(df["Smoking"].isna(), np.nan, df["Smoking"].isin([2, 3]).astype(float))
            elif name == "stroke":
                he, inf = df["CerebralHe"], df["CerebralIn"]
                out[name] = np.where((he == 1) | (inf == 1), 1.0, np.where((he == 0) & (inf == 0), 0.0, np.nan))
            else:
                out[name] = df[sh].astype(float)
        else:
            out[name] = df[nh].astype(float) * factor
    return out


def clean_shared(x):
    """Fixed rules (no learning), applied identically to both datasets after harmonisation: age capped at 80 and the
    Shanghai implausible-value rules of data.prepare that concern shared features (creatinine < 35 umol/L, height <
    120 cm with its BMI, systolic <= diastolic pressure, LDL > total cholesterol -> missing)."""
    x = x.copy()
    x["age"] = x["age"].clip(upper=AGE_CAP)
    rules = [(x["creatinine"] < 35, ["creatinine"]), (x["height"] < 120, ["height", "bmi"]),
             (x["sbp"] <= x["dbp"], ["sbp", "dbp"]), (x["ldl"] > x["total_cholesterol"], ["ldl", "total_cholesterol"])]
    counts = {}
    for mask, cols in rules:
        counts["+".join(cols)] = int(mask.sum())
        x.loc[mask, cols] = np.nan
    return x, counts


def shared_settings():
    """Feature settings fixed before training (see d_analysis_plan.md).

    primary      f1, f2: all shared features except the four non-comparable self-reported items
    sensitivity 1  f2_nodrift: primary f2 without HDL, albumin, total protein and urea
    sensitivity 2  f1_all17, f2_all17: all 17 original shared f1 features (f2_all17 adds the labs)
    sensitivity 3  f1_nowaist, f2_nowaist: primary without waist
    """
    f1_all = [s[0] for s in SHARED if s[1] == "f1"]
    labs = [s[0] for s in SHARED if s[1] == "f2"]
    f1 = [c for c in f1_all if c not in NONCOMPARABLE]
    f2 = f1 + labs
    return {"f1": f1, "f2": f2, "f2_nodrift": [c for c in f2 if c not in DRIFT],
            "f1_all17": f1_all, "f2_all17": f1_all + labs,
            "f1_nowaist": [c for c in f1 if c not in WAIST], "f2_nowaist": [c for c in f2 if c not in WAIST]}


def full_table(check):
    """One row per shared feature: both columns, definitions, original units, factor, stats after conversion."""
    nh = {n: (src, desc) for n, src, _, desc in N.COLUMNS}
    rows = []
    for name, st, sh, nhc, unit, factor, note in SHARED:
        sd, su, basis = SH_INFO[sh]
        src, desc = nh[nhc]
        c = check.set_index("feature").loc[name]
        fmt = lambda ds: (f"{c[f'{ds}_median']:.3g} ({c[f'{ds}_p01']:.3g}-{c[f'{ds}_p99']:.3g})"
                          if pd.isna(c.get(f"{ds}_mean")) else f"{100 * c[f'{ds}_mean']:.1f}% yes")
        rows.append({"analysis": R.POST_HOC, "feature": name, "set": st,
                     "primary": name not in NONCOMPARABLE, "sens1_f2_nodrift": name not in NONCOMPARABLE + DRIFT,
                     "sens2_all17": True, "sens3_nowaist": name not in NONCOMPARABLE + WAIST,
                     "shanghai_column": sh, "shanghai_definition": sd, "shanghai_unit": su, "shanghai_unit_basis": basis,
                     "nhanes_column": f"{nhc} ({src})", "nhanes_definition": desc,
                     "nhanes_unit": {"age": "years", "male": "0/1", "pulse": "beats/min (60-second count)",
                                     "smoker_now": "0/1"}.get(nhc, desc.split(", ")[-1] if ", " in desc else "0/1"),
                     "harmonised_unit": unit, "nhanes_factor": factor,
                     "shanghai_median_p01_p99": fmt("Shanghai"), "nhanes_median_p01_p99": fmt("NHANES"),
                     "median_ratio_nhanes_to_shanghai": c["median_ratio_nhanes_to_shanghai"],
                     "shanghai_missing_%": c["Shanghai_missing_%"], "nhanes_missing_%": c["NHANES_missing_%"],
                     "note": note})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "d_mapping_full.csv", index=False)
    return out


def mapping():
    data = {ds: R.load(ds) for ds in R.DATASETS}
    # every column of each dataset's own f2 is either mapped or dropped with a reason
    used = {"Shanghai": set(), "NHANES": set()}
    for _, _, sh, nh, *_ in SHARED:
        used["Shanghai"].add(sh)
        used["NHANES"].add(nh)
    gaps = []
    for ds, (dev, _, settings, _) in data.items():
        for c in settings["f2"]:
            if c not in used[ds] and c not in DROPPED[ds]:
                gaps.append((ds, c))
    if gaps:
        raise ValueError(f"columns without a decision: {gaps}")

    tab = pd.DataFrame(SHARED, columns=["feature", "set", "shanghai_column", "nhanes_column", "unit",
                                        "nhanes_factor", "note"])
    tab.insert(0, "analysis", R.POST_HOC)
    tab.to_csv(OUT / "d_feature_mapping.csv", index=False)
    dropped = pd.DataFrame([{"analysis": R.POST_HOC, "dataset": ds, "column": c, "reason": r,
                             "in_own_f1": c in data[ds][2]["f1"]}
                            for ds, d in DROPPED.items() for c, r in d.items() if c in data[ds][2]["f2"]])
    dropped.to_csv(OUT / "d_dropped_columns.csv", index=False)

    rows = []
    for name, st, *_ in SHARED:
        r = {"analysis": R.POST_HOC, "feature": name, "set": st}
        for ds, (dev, test, _, _) in data.items():
            v = harmonise(ds, pd.concat([dev, test], ignore_index=True))[name].dropna()
            q = v.quantile([0.01, 0.5, 0.99])
            r |= {f"{ds}_n": len(v), f"{ds}_missing_%": 100 * (1 - len(v) / (len(dev) + len(test))),
                  f"{ds}_p01": q[0.01], f"{ds}_median": q[0.5], f"{ds}_p99": q[0.99], f"{ds}_min": v.min(),
                  f"{ds}_max": v.max()}
            if v.nunique() <= 2:
                r[f"{ds}_mean"] = v.mean()
        binary = r.get("Shanghai_mean") is not None
        r["median_ratio_nhanes_to_shanghai"] = (np.nan if binary or r["Shanghai_median"] == 0
                                                else r["NHANES_median"] / r["Shanghai_median"])
        rows.append(r)
    check = pd.DataFrame(rows)
    check.to_csv(OUT / "d_unit_check.csv", index=False)
    s = shared_settings()
    print(f"shared f1: {len(s['f1'])} features, shared f2: {len(s['f2'])} features")
    cols = ["feature", "set", "Shanghai_median", "NHANES_median", "median_ratio_nhanes_to_shanghai", "Shanghai_p01",
            "NHANES_p01", "Shanghai_p99", "NHANES_p99", "Shanghai_missing_%", "NHANES_missing_%", "Shanghai_mean",
            "NHANES_mean"]
    print(check[cols].round(3).to_string())
    print(dropped.groupby("dataset").size())
    full = full_table(check)
    print({k: len(v) for k, v in s.items()})
    return full, dropped


# ---------------------------------------------------------------- training (after approval of the mapping)
CK_D = R.CKPT / "cross_dataset"
OTHER = {"Shanghai": "NHANES", "NHANES": "Shanghai"}
MODELS_D = ["lr", "rf", "xgb", "tabpfn"]


def harmonised_data():
    """{ds: {"dev": (x, y_frame), "test": (x, y_frame)}} with shared features after the fixed rules."""
    out, rule_counts = {}, []
    for ds in R.DATASETS:
        dev, test, _, _ = R.load(ds)
        out[ds] = {}
        for split, df in [("dev", dev), ("test", test)]:
            x, counts = clean_shared(harmonise(ds, df.reset_index(drop=True)))
            out[ds][split] = (x, df[["NO", "t1", "t2"]].reset_index(drop=True))
            rule_counts.append({"dataset": ds, "split": split, **counts,
                                "age_capped": int((harmonise(ds, df)["age"] > AGE_CAP).sum())})
    return out, pd.DataFrame(rule_counts)


def fit_one(train_ds, setting, task, model, data):
    """One fit on the whole dev set of train_ds, scored on both test sets. Preprocessing and the decision rule are
    learned from train_ds only (train_predict). Nothing is fitted twice."""
    run = M.Run(task, setting, model, "i0", "tuned")
    path = CK_D / f"train_{train_ds.lower()}" / f"{run.id}.joblib"
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = shared_settings()[setting]
    xd, yd = data[train_ds]["dev"]
    xt_own = data[train_ds]["test"][0][cols]
    xt_other = data[OTHER[train_ds]]["test"][0][cols]
    out = M.train_predict(run, xd[cols], yd[task].to_numpy(), xt_own, seed=42, n_trials=R.N_TRIALS)
    pipe = out.pop("pipeline")
    proba = {train_ds: out.pop("proba"), OTHER[train_ds]: M.predict(pipe, task, xt_other)}
    out |= {"proba": proba, "run_id": run.id, "train": train_ds, "setting": setting,
            "features_kept": list(pipe.named_steps["clean"].columns_)}
    tmp = path.with_suffix(".tmp")
    joblib.dump(out, tmp)
    tmp.replace(path)
    return str(path)


def jobs(kind):
    out = []
    for train_ds in R.DATASETS:
        for setting in shared_settings():
            for task in ["t1", "t2"]:
                for m in MODELS_D:
                    if (m == "tabpfn") == (kind == "tabpfn"):
                        out.append((train_ds, setting, task, m))
    return out


def fit(kind, n_jobs=14):
    data, counts = harmonised_data()
    counts.assign(analysis=R.POST_HOC).to_csv(OUT / "d_fixed_rule_counts.csv", index=False)
    todo = jobs(kind)
    print(f"{kind}: {len(todo)} fits", flush=True)
    if kind == "tabpfn":
        if not M.tabpfn_available():
            print("TabPFN not available")
            return
        for j in todo:
            print(j, flush=True)
            fit_one(*j, data)
    else:
        joblib.Parallel(n_jobs=n_jobs, verbose=5)(joblib.delayed(fit_one)(*j, data) for j in todo)


# ---------------------------------------------------------------- analysis
def _score(task, y, p, rule):
    ci = E.bootstrap_ci(task, y, p, rule, n_boot=R.N_BOOT, seed=0)
    cal = R.bootstrap(task, y, p, lambda yy, pp: R.calibration_all(task, yy, pp)).drop(columns="n_boot_used")
    return pd.concat([ci, cal]).reset_index(names="metric")


def _drop(task, y, p_ext, p_int, metrics):
    rows = []
    for metric in metrics:
        bd = R.bootstrap_diff(task, y, p_ext, p_int, metric, n_boot=R.N_BOOT)
        rows.append({"metric": metric, **bd})
    return rows


SETTING_LABEL = {"f1": "primary", "f2": "primary", "f2_nodrift": "S1 no drift labs", "f1_all17": "S2 all 17",
                 "f2_all17": "S2 all 17", "f1_nowaist": "S3 no waist", "f2_nowaist": "S3 no waist"}
DROP_METRICS = {"t1": ["auroc", "auroc_pre", "auroc_dm", "auprc_dm", "brier"], "t2": ["auroc", "auprc", "brier"]}


def analyze(n_jobs=14):
    data, _ = harmonised_data()
    fits = {}
    for path in CK_D.glob("train_*/*.joblib"):
        f = joblib.load(path)
        fits[(f["train"], f["setting"], f["run_id"].split("__")[0], f["run_id"].split("__")[2])] = f
    print(f"{len(fits)} fits found (expected 112)")
    # metrics per (fit, test set)
    tasks = []
    for (tr, st, t, m), f in fits.items():
        for te in R.DATASETS:
            y = data[te]["test"][1][t].to_numpy()
            tasks.append(((tr, te, st, t, m), t, y, f["proba"][te], f["rule_tuned"]))
    res = joblib.Parallel(n_jobs=n_jobs, verbose=2)(joblib.delayed(_score)(t, y, p, rule) for _, t, y, p, rule in tasks)
    long = []
    for (key, *_), r in zip(tasks, res):
        tr, te, st, t, m = key
        long.append(r.assign(train=tr, test=te, direction="internal" if tr == te else "external", setting=st,
                             analysis_set=SETTING_LABEL[st], task=t, model=m))
    # CDRS reference on t2, each test set (published inputs, not trained)
    for te in R.DATASETS:
        f = R.saved_final(te)["t2__cdrs__cdrs__i0__default"]
        y = data[te]["test"][1]["t2"].to_numpy()
        r = E.bootstrap_ci("t2", y, f["proba"], f["rule_tuned"], n_boot=R.N_BOOT, seed=0).reset_index(names="metric")
        long.append(r.assign(train="none (published score)", test=te, direction="reference", setting="cdrs",
                             analysis_set="CDRS reference", task="t2", model="cdrs"))
    long = pd.concat(long, ignore_index=True)
    long.insert(0, "analysis", R.POST_HOC)
    long.to_csv(OUT / "d_metrics_long.csv", index=False)
    # drop = external - internal on the same test set, paired bootstrap
    dtasks = []
    for te in R.DATASETS:
        tr_ext = OTHER[te]
        for st in shared_settings():
            for t in ["t1", "t2"]:
                for m in MODELS_D:
                    if (tr_ext, st, t, m) in fits and (te, st, t, m) in fits:
                        y = data[te]["test"][1][t].to_numpy()
                        dtasks.append(((te, st, t, m), t, y, fits[(tr_ext, st, t, m)]["proba"][te],
                                       fits[(te, st, t, m)]["proba"][te]))
    dres = joblib.Parallel(n_jobs=n_jobs, verbose=2)(
        joblib.delayed(_drop)(t, y, pe, pi, DROP_METRICS[t]) for _, t, y, pe, pi in dtasks)
    rows = []
    for (key, *_), rr in zip(dtasks, dres):
        te, st, t, m = key
        for r in rr:
            rows.append({"analysis": R.POST_HOC, "test": te, "trained_on_external": OTHER[te], "setting": st,
                         "analysis_set": SETTING_LABEL[st], "task": t, "model": m, **r})
    drop = R.holm_by(pd.DataFrame(rows), ["test", "setting", "task", "metric"])
    drop.to_csv(OUT / "d_drop_external_minus_internal.csv", index=False)
    # feature counts actually used
    pd.DataFrame([{"train": k[0], "setting": k[1], "task": k[2], "model": k[3], "n_features_in": len(shared_settings()[k[1]]),
                   "n_features_kept": len(f["features_kept"]), "seconds": f["seconds"], "params": str(f["params"]),
                   "rule_tuned": str(f["rule_tuned"])} for k, f in fits.items()]).to_csv(OUT / "d_fits.csv", index=False)
    # predictions of all fits on both test sets
    preds = []
    for (tr, st, t, m), f in fits.items():
        for te in R.DATASETS:
            ids, y = data[te]["test"][1]["NO"], data[te]["test"][1][t]
            preds.append(R.predictions_frame(f["run_id"], t, ids, y, f["proba"][te], f["rule_tuned"],
                                             f["rule_default"]).assign(train=tr, test=te))
    pd.concat(preds).to_csv(OUT / "test_predictions_cross.csv.gz", index=False)
    summary_tables(long, drop)


def summary_tables(long, drop):
    key = {"t1": "auroc", "t2": "auroc"}
    m = long[(long["metric"] == "auroc") & (long["model"] != "cdrs")].copy()
    m["cell"] = m.apply(lambda r: f"{r.estimate:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})", axis=1)
    w = m.pivot_table(index=["analysis_set", "setting", "task", "model"], columns=["test", "direction"], values="cell",
                      aggfunc="first")
    w.to_csv(OUT / "d_auroc_table.csv")
    d = drop[drop["metric"] == "auroc"].copy()
    d["cell"] = d.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f})", axis=1)
    dw = d.pivot_table(index=["analysis_set", "setting", "task", "model"], columns="test", values="cell", aggfunc="first")
    dw.to_csv(OUT / "d_drop_auroc_table.csv")
    print(w.to_string())
    print(dw.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "mapping"
    if cmd == "fit-cpu":
        fit("cpu", int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    elif cmd == "fit-tabpfn":
        fit("tabpfn")
    elif cmd == "analyze":
        analyze()
    else:
        mapping()
