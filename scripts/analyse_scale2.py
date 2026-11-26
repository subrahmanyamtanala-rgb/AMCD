#!/usr/bin/env python3
"""Is per-slice scale adaptation worth having? (BraTS)

Merges the fixed-radius grids (--suite fixedgrid and --suite scale2), picks the
best fixed cell on the 20% calibration patients, and compares it on the 80%
test patients with: the oracle per-slice radii (ground-truth tumour size; an
upper bound for any adaptive scale), the global spectrum scale (v1), the
candidate scale (v2) and, if given, region growing from the main run.

python scripts/analyse_scale2.py --grid results/brats_grid --scale2 results/brats_scale2 \
       --main results/brats --tables out/tables
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

B, SEED = 2000, 0


def boot(x, rng):
    x = np.asarray(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--scale2", required=True)
    ap.add_argument("--main", default="")
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = pd.concat([pd.read_csv(os.path.join(a.grid, "per_slice.csv")),
                   pd.read_csv(os.path.join(a.scale2, "per_slice.csv"))])
    d = d[d.has_tumour == 1].drop_duplicates(["id", "method"])
    if a.main:
        m = pd.read_csv(os.path.join(a.main, "per_slice.csv"))
        d = pd.concat([d, m[(m.has_tumour == 1) & (m.method == "RegionGrow")]])
    h = d.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100)
    cal, test = d[h < 20], d[h >= 20]
    grid = sorted(x for x in d.method.unique() if x.startswith("G"))
    calm = cal[cal.method.isin(grid)].groupby("method").dice.mean()
    best = calm.idxmax()
    piv = test.pivot(index="id", columns="method", values="dice")
    rows, R = [], dict(best_fixed=best, cal_grid=calm.round(4).to_dict(),
                       test_grid=test[test.method.isin(grid)].groupby("method").dice.mean().round(4).to_dict())
    order = [best] + sorted(x for x in piv.columns if x.startswith("ORACLE")) + \
            [x for x in ("v1-noAsym", "v2", "RegionGrow") if x in piv.columns]
    for mth in order:
        x = piv[mth].dropna()
        mu, lo, hi = boot(x, rng)
        if mth == best:
            dd = pd.Series(0.0, index=x.index)
        else:
            j = piv[[best, mth]].dropna()
            dd = j[mth] - j[best]
        p = wilcoxon(dd[dd != 0]).pvalue if mth != best and (dd != 0).sum() >= 5 else np.nan
        R[mth] = dict(dice=mu, lo=lo, hi=hi, delta_vs_best=float(dd.mean()), p_vs_best=p, n=int(len(x)))
        lab = {"v1-noAsym": "Global spectrum $r^\\star$", "v2": "Candidate scale (v2)", "RegionGrow": "Region growing"}.get(
            mth, f"Oracle $r_o=\\mathrm{{round}}({int(mth[6:]) / 100:.2f}\\,R_{{eq}})$" if mth.startswith("ORACLE")
            else f"Fixed $(r_o,r_c)=({mth[1:-1]},{mth[-1]})$, calibrated")
        ps = "--" if np.isnan(p) else (r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}")
        rows.append(f"{lab} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {dd.mean():+.3f} & {ps} \\\\")
    tex = "\n".join([r"\begin{table}[t]", r"\centering",
                     r"\caption{BraTS test patients: best fixed radius (chosen on calibration patients over $r_o\in\{1,\dots,20\}$, $r_c\in\{1,2,3\}$) against oracle per-slice radii from the reference tumour size (an upper bound for any adaptive scale), the two image-adaptive scales and region growing. $\Delta$ and uncorrected paired Wilcoxon $p$ are relative to the calibrated fixed radius.}",
                     r"\label{tab:oracle}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                     r"\begin{tabular}{lccc}", r"\toprule", r"Scale & Dice [95\% CI] & $\Delta$ & $p$ \\", r"\midrule",
                     *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    open(os.path.join(a.tables, "tab_oracle.tex"), "w").write(tex + "\n")
    json.dump(R, open(os.path.join(a.tables, "scale2.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
