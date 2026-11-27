#!/usr/bin/env python3
"""Freeze the CLAHE-free configurations on the calibration patients only.

Reads results/brats_simp/per_slice.csv, DISCARDS every test-patient row before any
statistic is computed, and for each pipeline (NC: full MCD without CLAHE; SP: simplified
MCD) picks the cell with the highest mean Dice on the calibration patients (ties: smaller
r_o, then smaller r_c). Writes results/frozen_configs.json with the configurations, the
calibration means of every cell, and the SHA-256 of the input file. An existing frozen
file is never overwritten (use --force only if the grid itself was re-run).

python scripts/freeze_configs.py
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_experiments import SIMP  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..")


def is_cal(df):
    return df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) < 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=os.path.join(HERE, "results", "brats_simp", "per_slice.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "frozen_configs.json"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} exists; the configuration is already frozen (refusing to overwrite)")
    raw = open(a.grid, "rb").read()
    d = pd.read_csv(a.grid)
    d = d[(d.has_tumour == 1)]
    d = d[is_cal(d)]  # calibration patients only; test rows are dropped here
    out = dict(created=datetime.datetime.now().isoformat(timespec="seconds"),
               grid_file=os.path.relpath(a.grid, HERE), grid_sha256=hashlib.sha256(raw).hexdigest(),
               n_calibration_patients=int(d.patient.nunique()),
               rule="highest mean Dice on calibration patients; ties to smaller r_o, then smaller r_c",
               note="selection used calibration-patient rows only")
    for key, pre in (("MCD-noCLAHE", "NC"), ("SMCD", "SP")):
        cells = sorted(m for m in d.method.unique() if m.startswith(pre))
        cm = d[d.method.isin(cells)].groupby("method").dice.mean()
        best = sorted(cells, key=lambda m: (-round(cm[m], 6), int(m[2:4]), int(m[4])))[0]
        out[key] = dict(cell=best, r_o=int(best[2:4]), r_c=int(best[4]), cal_dice=float(cm[best]),
                        config=SIMP[best], cal_grid={k: round(float(v), 4) for k, v in cm.items()})
        print(f"{key}: {best} (calibration Dice {cm[best]:.4f})")
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
