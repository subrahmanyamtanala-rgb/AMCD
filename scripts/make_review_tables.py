#!/usr/bin/env python3
"""Fixed-scale vs adaptive-scale comparison (second review, Sec. 6).

Reads per_slice.csv from `--suite fixedgrid` runs (one per dataset), then:
  1. splits patients 20/80 with the same hash as the detection study;
  2. selects the best fixed-radius cell G<ro><rc> by mean Dice on the
     calibration patients only (validation-optimised fixed radius);
  3. on the test patients, compares F11, F21, F32, the selected optimum,
     the global spectrum scale (v1-noAsym) and the candidate scale (v2):
     mean Dice with patient-level bootstrap CIs, Holm-corrected patient-level
     Wilcoxon tests of v2 against each, and size-stratified Dice / sensitivity
     / HD95 / ASSD;
  4. reports Spearman rho between the candidate scale r_cand and the reference
     equivalent radius on clinical data, with a patient-level bootstrap CI.

python scripts/make_review_tables.py --figshare results/figshare_grid --brats results/brats_grid --tables out/tables
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

B, SEED = 2000, 0
SHOW = ["G11", "G21", "G32", "OPT", "v1-noAsym", "v2"]
LABEL = {"G11": "Fixed (1,1)", "G21": "Fixed (2,1)", "G32": "Fixed (3,2)",
         "v1-noAsym": "Global spectrum $r^\\star$", "v2": "Candidate scale (v2)"}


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
    d = (x - y)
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


def analyse(path, name, rng, R):
    df = pd.read_csv(os.path.join(path, "per_slice.csv"))
    df = df[df.has_tumour == 1]
    cal, test = split(df)
    grid = sorted(m for m in df.method.unique() if m.startswith("G"))
    cal_means = cal[cal.method.isin(grid)].groupby("method").dice.mean()
    opt = cal_means.idxmax()
    R[f"{name}_opt"] = dict(cell=opt, cal_dice=float(cal_means.max()),
                            cal_all={k: float(v) for k, v in cal_means.items()})
    test = test.copy()
    test.loc[test.method == opt, "method"] = "OPT_" + opt
    rows, pv = [], {}
    for m in SHOW:
        mm = "OPT_" + opt if m == "OPT" else m
        g = test[test.method == mm]
        if g.empty:
            continue
        mu, lo, hi = boot_ci(g, "dice", rng)
        R[f"{name}_{m}"] = dict(dice=mu, lo=lo, hi=hi, sens=g.sensitivity.mean(), hd95=g.hd95.mean(), assd=g.assd.mean())
        if m != "v2":
            pv[m] = pat_test(test, "v2", mm)
        lab = f"Fixed {opt[1]},{opt[2]} (val.-optimised)" if m == "OPT" else LABEL[m]
        rows.append([m, lab, f"{mu:.3f} [{lo:.3f}, {hi:.3f}]", f"{g.sensitivity.mean():.3f}", f"{g.hd95.mean():.1f}"])
    adj = holm(pv)
    R[f"{name}_p_v2_vs"] = adj
    body = [f"{lab} & {d} & {s} & {h} & {fp(adj.get(m)) if m != 'v2' else '--'} \\\\" for m, lab, d, s, h in rows]
    # candidate-scale size tracking on clinical data
    v2 = df[df.method == "v2"].dropna(subset=["r_cand"])
    req = np.sqrt(v2.gt_area / np.pi).values
    rc = v2.r_cand.values
    pats = v2.patient.values
    up = np.unique(pats)
    ix = {p: np.where(pats == p)[0] for p in up}
    bs = [spearmanr(rc[k], req[k]).correlation for k in
          (np.concatenate([ix[p] for p in rng.choice(up, len(up))]) for _ in range(B))]
    R[f"{name}_rho_rcand"] = (float(spearmanr(rc, req).correlation),
                              float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
    # size strata on the test patients
    srows = []
    v = test[test.method == "v2"]
    edges = np.quantile(v.gt_area, [0, 1 / 3, 2 / 3, 1])
    for m in ("OPT", "v1-noAsym", "v2"):
        mm = "OPT_" + opt if m == "OPT" else m
        g = test[test.method == mm].copy()
        g["t"] = pd.cut(g.gt_area, edges, labels=["S", "M", "L"], include_lowest=True)
        for t, h in g.groupby("t", observed=True):
            srows.append(f"{name} & {LABEL.get(m, 'Fixed opt.')} & {t} & {len(h)} & {h.dice.mean():.3f} & {h.sensitivity.mean():.3f} & {h.hd95.mean():.1f} & {h.assd.mean():.1f} \\\\")
            R[f"{name}_size_{m}_{t}"] = dict(n=len(h), dice=h.dice.mean(), sens=h.sensitivity.mean(),
                                             hd95=h.hd95.mean(), assd=h.assd.mean())
    return body, srows, test.patient.nunique(), cal.patient.nunique()


def wrap(body, cap, lab, cols, head, star=False):
    env = "table*" if star else "table"
    return "\n".join([f"\\begin{{{env}}}[t]", r"\centering", f"\\caption{{{cap}}}", f"\\label{{{lab}}}",
                      r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{cols}}}",
                      r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", f"\\end{{{env}}}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figshare")
    ap.add_argument("--brats")
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    rng = np.random.default_rng(SEED)
    R, body, srows, notes = {}, [], [], []
    for name, p in (("Figshare", a.figshare), ("BraTS", a.brats)):
        if not p:
            continue
        b, s, nt, nc = analyse(p, name, rng, R)
        body += [f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}}} ({nt} test patients; optimum chosen on {nc} calibration patients)}} \\\\"] + b + [r"\midrule"]
        srows += s + [r"\midrule"]
    body, srows = body[:-1], srows[:-1]
    open(os.path.join(a.tables, "tab_scale_comparison.tex"), "w").write(wrap(
        body, "Fixed versus adaptive scale on held-out test patients (orientation-independent scoring, no asymmetry cue). Mean Dice with patient-level bootstrap 95\\% CI; $p$: Holm-corrected patient-level Wilcoxon test of the candidate scale (v2) against each configuration.",
        "tab:scale_cmp", "lcccc", r"Configuration & Dice [95\% CI] & Sens. & HD95 & $p$ vs v2 \\"))
    open(os.path.join(a.tables, "tab_scale_size.tex"), "w").write(wrap(
        srows, "Size-stratified test-patient results (reference-area tertiles of each dataset) for the validation-optimised fixed radius, the global spectrum scale and the candidate scale.",
        "tab:scale_size", "lllccccc", r"Dataset & Scale & Size & $n$ & Dice & Sens. & HD95 & ASSD \\", star=True))
    with open(os.path.join(a.tables, "review_scale.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else (o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
