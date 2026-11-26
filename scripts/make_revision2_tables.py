#!/usr/bin/env python3
"""Summarise --suite revision2 results (r_o = 6..20 vs oracle tumour-size scales).

1. Splits BraTS patients 20/80 with the same patient-ID hash as the rest of the paper.
2. Selects the peak fixed radius R<ro> on the 20% calibration patients.
3. Evaluates all fixed radii (R06..R20), the calibration optimum (OPT), and the
   three oracle rules (Oracle-derive, Oracle-half, Oracle-quarter) on the 80%
   held-out test patients with patient-level bootstrap 95% CIs, Holm-corrected
   patient-level Wilcoxon tests vs OPT, and size-tertile breakdowns.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

B, SEED = 2000, 0


def split(df, frac=0.2):
    h = df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100)
    return df[h < frac * 100], df[h >= frac * 100]


def boot_ci(g, col, rng):
    s = g.groupby("patient")[col].agg(["sum", "count"])
    sm, ct = s["sum"].values, s["count"].values
    n = len(sm)
    if n == 0:
        return np.nan, np.nan, np.nan
    st = [sm[k].sum() / ct[k].sum() for k in (rng.integers(0, n, n) for _ in range(B))]
    return sm.sum() / ct.sum(), np.percentile(st, 2.5), np.percentile(st, 97.5)


def pat_test(df, a, b):
    x = df[df.method == a].groupby("patient").dice.mean()
    y = df[df.method == b].groupby("patient").dice.mean()
    x, y = x.align(y, join="inner")
    d = x - y
    d = d[d != 0]
    return wilcoxon(d).pvalue if len(d) >= 5 else np.nan


def holm(pv):
    keys = [k for k in pv if not np.isnan(pv[k])]
    out, run = {}, 0.0
    for i, k in enumerate(sorted(keys, key=pv.get)):
        run = max(run, min(1.0, (len(keys) - i) * pv[k]))
        out[k] = run
    return out


def fp(p):
    return "--" if p is None or np.isnan(p) else (r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brats", required=True)
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(os.path.join(a.brats, "per_slice.csv"))
    df = df[df.has_tumour == 1]
    cal, test = split(df)

    fixed_cols = sorted(m for m in df.method.unique() if m.startswith("R"))
    oracles = [m for m in ("Oracle-derive", "Oracle-half", "Oracle-quarter") if m in df.method.unique()]
    cal_means = cal[cal.method.isin(fixed_cols)].groupby("method").dice.mean()
    opt = cal_means.idxmax()

    out = {
        "cal_patients": int(cal.patient.nunique()),
        "test_patients": int(test.patient.nunique()),
        "cal_opt": opt,
        "cal_dice": {k: float(v) for k, v in cal_means.items()},
        "test": {},
    }

    pv = {}
    for m in fixed_cols + oracles:
        if m != opt:
            pv[m] = pat_test(test, m, opt)
    adj = holm(pv)
    out["p_vs_opt"] = adj

    rows = []
    for m in fixed_cols + oracles:
        g = test[test.method == m]
        mu, lo, hi = boot_ci(g, "dice", rng)
        out["test"][m] = dict(
            dice=float(mu), lo=float(lo), hi=float(hi),
            sens=float(g.sensitivity.mean()), prec=float(g.precision.mean()),
            hd95=float(g.hd95.mean()), assd=float(g.assd.mean()),
            mean_ro=float(g.r_o.mean()),
            p_vs_opt=None if m == opt else float(adj.get(m, np.nan)),
        )
        tag = f"{m} (val. peak)" if m == opt else m
        rows.append(
            f"{tag} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.sensitivity.mean():.3f} & "
            f"{g.precision.mean():.3f} & {g.hd95.mean():.1f} & {fp(adj.get(m)) if m != opt else '--'} \\\\"
        )

    # Size-tertile breakdown comparing peak fixed radius vs oracles on test patients
    ref = test[test.method == opt]
    edges = np.quantile(ref.gt_area, [0, 1 / 3, 2 / 3, 1])
    srows = []
    out["size_strata"] = {}
    for m in [opt] + oracles:
        g = test[test.method == m].copy()
        g["t"] = pd.cut(g.gt_area, edges, labels=["S", "M", "L"], include_lowest=True)
        for t, h in g.groupby("t", observed=True):
            srows.append(
                f"{m} & {t} & {len(h)} & {h.dice.mean():.3f} & {h.sensitivity.mean():.3f} & "
                f"{h.hd95.mean():.1f} & {h.assd.mean():.1f} \\\\"
            )
            out["size_strata"][f"{m}_{t}"] = dict(
                n=int(len(h)), dice=float(h.dice.mean()), sens=float(h.sensitivity.mean()),
                hd95=float(h.hd95.mean()), assd=float(h.assd.mean()),
            )

    def wrap(body, cap, lab, cols, head):
        return "\n".join([
            r"\begin{table}[t]", r"\centering", f"\\caption{{{cap}}}", f"\\label{{{lab}}}",
            r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{cols}}}",
            r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}"
        ])

    with open(os.path.join(a.tables, "tab_revision2.tex"), "w") as f:
        f.write(wrap(
            rows,
            f"Larger fixed radii ($r_o\\in\\{{6..20\\}}, r_c=1$) versus ground-truth oracle scales on BraTS test patients ({out['test_patients']} test / {out['cal_patients']} calibration patients; no asymmetry cue). $p$: Holm-corrected patient-level Wilcoxon test vs.\\ validation peak ({opt}).",
            "tab:rev2", "lccccc", r"Method & Dice [95\% CI] & Sens. & Prec. & HD95 & $p$ vs.\ peak \\"
        ))
    with open(os.path.join(a.tables, "tab_revision2_size.tex"), "w") as f:
        f.write(wrap(
            srows,
            f"Size-tertile BraTS test results for validation peak ({opt}) vs.\\ oracle scales.",
            "tab:rev2_size", "llccccc", r"Method & Size & $n$ & Dice & Sens. & HD95 & ASSD \\"
        ))
    with open(os.path.join(a.tables, "revision2.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
