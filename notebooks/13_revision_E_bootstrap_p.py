"""Bootstrap p values that are never 0 (post hoc, after the audit), applied to the revision tables already written.

evaluation.bootstrap_diff gives p = 2 * min(#d <= 0, #d >= 0) / B, which is 0 when no resample crosses 0. The revision
scripts now use revision.bootstrap_diff, p = (count + 1) / (B + 1) with the same count and the same resamples
(diff and ci unchanged). Rerunning every analysis for that would rewrite figures and prediction files, so this script
converts the stored p exactly: with B = 1,000 resamples used, p * 1000 is the even integer count (checked for every
row; a row that fails the check stops the script), and the new p is (count + 1) / 1001. Holm is then recomputed with
each table's own families. Only bootstrap rows change; t-test and DeLong p values are left as they are.
Run once; a table that already has n_boot_used is skipped.
    .venv/Scripts/python.exe notebooks/13_revision_E_bootstrap_p.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import src.revision as R

B = R.N_BOOT
# file, rows that hold a bootstrap p, Holm families (None = no Holm column)
TABLES = [
    ("A1_nhanes_lr_i0/a1_tabpfn_vs_comparators.csv", lambda d: d["test"].str.startswith("paired bootstrap"),
     ["family", "test"]),
    ("A4_daily_lab_correction/a4_comparison.csv", lambda d: d["test"].str.startswith("paired bootstrap"), None),
    ("A5_corrections/a5_class_weight_check.csv", lambda d: d["setting"] == "test, final tuned models", None),
    ("C_f1_vs_f2/c_f2_minus_f1.csv", lambda d: pd.Series(True, index=d.index), ["dataset", "task", "family", "metric"]),
    ("C_f1_vs_f2/c_ggt_check.csv", lambda d: pd.Series(True, index=d.index), ["task", "subset"]),
    ("D_cross_dataset/d_drop_external_minus_internal.csv", lambda d: pd.Series(True, index=d.index),
     ["test", "setting", "task", "metric"]),
]


def convert(name, rows, fam):
    path = R.OUT / name
    d = pd.read_csv(path)
    if "n_boot_used" in d.columns:
        print("skip (already converted)", name)
        return None
    m = rows(d).to_numpy()
    count = d.loc[m, "p"].to_numpy() * B
    bad = np.abs(count - np.round(count)) > 1e-6
    bad |= np.round(count).astype(int) % 2 == 1
    assert not bad.any(), (name, d.loc[m, "p"][bad])
    old = d["p"].copy()
    d.loc[m, "p"] = (np.round(count) + 1) / (B + 1)
    d.loc[m, "p"] = d.loc[m, "p"].clip(upper=1.0)
    d.insert(d.columns.get_loc("p") + 1, "n_boot_used", np.where(m, B, np.nan))
    if fam is not None:
        old_h = d["p_holm"].copy()
        cols = list(d.columns)
        d = R.holm_by(d.drop(columns="p_holm"), fam)[cols]
        print(f"{name}: {int(m.sum())} bootstrap p, {int((old[m] == 0).sum())} were 0; "
              f"max |p_holm change| {np.nanmax(np.abs(d['p_holm'] - old_h)):.4f}")
    else:
        print(f"{name}: {int(m.sum())} bootstrap p, {int((old[m] == 0).sum())} were 0")
    d.to_csv(path, index=False)
    return d


def c_wide(res):
    """c_f2_minus_f1_table.csv, built exactly as in notebooks/13_revision_C_f1_vs_f2.py."""
    show = res.assign(cell=res.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}), "
                                               f"p_holm {R.fmt_p(r.p_holm)}", axis=1))
    wide = show.pivot_table(index=["dataset", "task", "family", "model", "imbalance"], columns="metric", values="cell",
                            aggfunc="first")
    wide.to_csv(R.OUT / "C_f1_vs_f2" / "c_f2_minus_f1_table.csv")


if __name__ == "__main__":
    for name, rows, fam in TABLES:
        convert(name, rows, fam)
    c_wide(pd.read_csv(R.OUT / "C_f1_vs_f2" / "c_f2_minus_f1.csv"))
