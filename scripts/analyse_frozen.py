#!/usr/bin/env python3
"""Evaluate the frozen configurations (scripts/freeze_configs.py) on a cohort.

  BraTS 2021 test patients (contaminated: the test set informed earlier design decisions):
    python scripts/analyse_frozen.py --results results/brats_frozen --cohort brats --tag brats
  Independent cohort run with --slices brain (e.g. BraTS-Africa):
    python scripts/analyse_frozen.py --results results/indep_frozen --cohort independent --tag indep

Primary comparisons (fixed before any frozen run; Holm-corrected as one family of four):
  SMCD vs MCD-reported, SMCD vs RG-calibrated, MCD-noCLAHE vs MCD-reported, MCD-noCLAHE vs RG-calibrated.
Secondary (exploratory): Otsu-rule variants of SMCD, contrast and size subgroups,
label-free slice selection.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

B = 2000
LAB = {"MCD-reported": "MCD $(8,1)$ as reported (with CLAHE)", "MCD-noCLAHE": "MCD without CLAHE (frozen)",
       "SMCD": "Simplified MCD (frozen)", "SMCD-otsu3": "\\quad always 3 Otsu classes",
       "SMCD-otsu4": "\\quad always 4 Otsu classes", "RG-default": "Region growing, default",
       "RG-calibrated": "Region growing, calibrated"}
PRIMARY = [("SMCD", "MCD-reported"), ("SMCD", "RG-calibrated"), ("MCD-noCLAHE", "MCD-reported"),
           ("MCD-noCLAHE", "RG-calibrated")]


def is_cal(df):
    return df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) < 20


def ci(x):
    if isinstance(x, pd.Series):
        x = x.sort_index()
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(int(hashlib.md5(np.round(x, 10).tobytes()).hexdigest()[:8], 16))
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rbc(d):
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()) if len(d) else 0.0


def net_better(d):
    """Full-cohort effect: share of patients better minus share worse (ties count as 0)."""
    d = np.asarray(d, float)
    return float(((d > 0).sum() - (d < 0).sum()) / len(d)) if len(d) else np.nan


def fp(p):
    return "--" if p is None or np.isnan(p) else (r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}")


def holm(pv):
    out, run = {}, 0.0
    ks = sorted([k for k in pv if not np.isnan(pv[k])], key=pv.get)
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * pv[k]))
        out[k] = run
    return out


def paired(piv, a, b):
    d = (piv[a] - piv[b]).dropna()
    m, lo, hi = ci(d)
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
    return dict(delta=m, lo=lo, hi=hi, rbc=rbc(d.values), net_better=net_better(d.values), p=p, n=int(len(d)),
                n_changed=int(len(nz)))


def summarise(t, title, label, R, key):
    piv = t.pivot(index="patient", columns="method", values="dice")
    meths = [m for m in LAB if m in piv.columns]
    pv = {f"{a}|{b}": paired(piv, a, b)["p"] for a, b in PRIMARY if a in piv and b in piv}
    adj = holm(pv)
    rows, out = [], {}
    for m in meths:
        g = t[t.method == m].set_index("patient")
        mu, lo, hi = ci(g.dice)
        out[m] = dict(dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), sens=float(g.sensitivity.mean()),
                      prec=float(g.precision.mean()), hd95_med=float(g.hd95.median()), assd_med=float(g.assd.median()),
                      n=int(len(g)), runtime=float(g.runtime.mean()))
        rows.append(f"{LAB[m]} & {len(g)} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & "
                    f"{g.sensitivity.mean():.3f} & {g.precision.mean():.3f} & {g.hd95.median():.1f} & "
                    f"{g.assd.median():.1f} & {g.runtime.mean():.2f} \\\\")
    comp = []
    for a, b in PRIMARY + [("SMCD", "SMCD-otsu3"), ("SMCD", "SMCD-otsu4"), ("SMCD", "MCD-noCLAHE")]:
        if a in piv and b in piv:
            r = paired(piv, a, b)
            r["p_holm"] = adj.get(f"{a}|{b}")
            out[f"{a}_minus_{b}"] = r
            tag = "primary" if (a, b) in PRIMARY else "exploratory"
            ptxt = fp(r["p_holm"]) + " (Holm)" if tag == "primary" else fp(r["p"])
            comp.append(f"{LAB[a].replace(chr(92) + 'quad ', '')} $-$ {LAB[b].replace(chr(92) + 'quad ', '')} & "
                        f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] & {r['net_better']:+.2f} & "
                        f"{r['rbc']:+.2f} ({r['n_changed']}) & {ptxt} \\\\")
    R[key] = out
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", f"\\caption{{{title}}}", f"\\label{{{label}}}", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccccccc}", r"\toprule",
        r"Method & $n$ & Dice [95\% CI] & Median & Sens. & Prec. & HD95 & ASSD & Time (s) \\",
        r" & & & & & & \multicolumn{2}{c}{(median, mm)} & \\", r"\midrule", *rows, r"\midrule",
        r"Paired comparison & \multicolumn{2}{c}{$\Delta$Dice [95\% CI]} & Net better & \multicolumn{2}{c}{$r_{rb}$ (changed)} & \multicolumn{3}{c}{$p$} \\",
        r"\midrule",
        *[_comp_row(c) for c in comp],
        r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]) + "\n"


def _comp_row(c):
    name, delta, net, rb, p = [x.strip() for x in c.rstrip(" \\").split(" & ")]
    return (f"{name} & \\multicolumn{{2}}{{c}}{{{delta}}} & {net} & \\multicolumn{{2}}{{c}}{{{rb}}} & "
            f"\\multicolumn{{3}}{{c}}{{{p}}} \\\\")


def exploratory(t, R, key):
    """Otsu class usage and Dice by tumour-contrast tertile for SMCD."""
    s = t[t.method == "SMCD"]
    out = {"otsu4_share": float((s.otsu_classes == 4).mean()), "otsu2_share": float((s.otsu_classes == 2).mean())}
    if s.gt_contrast.notna().sum() > 30:
        e = np.quantile(s.gt_contrast.dropna(), [0, 1 / 3, 2 / 3, 1])
        tt = pd.cut(s.gt_contrast, e, labels=["low", "mid", "high"], include_lowest=True)
        for lab in ["low", "mid", "high"]:
            g = s[tt == lab]
            mu, lo, hi = ci(g.set_index("patient").dice)
            out[f"contrast_{lab}"] = dict(edges=[float(x) for x in e], dice=mu, lo=lo, hi=hi, n=int(len(g)),
                                          otsu4_share=float((g.otsu_classes == 4).mean()))
        for k in (3, 4):
            g = s[s.otsu_classes == k]
            out[f"dice_when_otsu{k}"] = float(g.dice.mean()) if len(g) else np.nan
    R[key + "_exploratory"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--cohort", choices=["brats", "independent"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    ap.add_argument("--frozen", default=os.path.join(os.path.dirname(__file__), "..", "results", "frozen_configs.json"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    fz = json.load(open(a.frozen))
    d = pd.read_csv(os.path.join(a.results, "per_slice.csv"))
    R = {"frozen": {k: fz[k]["cell"] for k in ("MCD-noCLAHE", "SMCD")}, "frozen_created": fz["created"]}
    rr = lambda c: f"$({int(c[2:4])},{int(c[4])})$"
    cells = f"MCD without CLAHE {rr(fz['MCD-noCLAHE']['cell'])}, simplified MCD {rr(fz['SMCD']['cell'])}"
    if a.cohort == "brats":
        t = d[(~is_cal(d)) & (d.has_tumour == 1)]
        tex = summarise(t, f"Frozen CLAHE-free configurations ({cells}; chosen on the calibration patients only) on the BraTS~2021 test patients, reference-selected slice. These patients informed earlier design decisions, so this is not an independent estimate. Primary comparisons Holm-corrected as one family of four; others exploratory. Net better: share of patients improved minus share worsened (all patients). $r_{{rb}}$: on patients whose Dice changed (their number in brackets).",
                        "tab:frozen_brats", R, "brats_test")
        exploratory(t, R, "brats_test")
        open(os.path.join(a.tables, f"tab_frozen_{a.tag}.tex"), "w").write(tex)
    else:
        if "slice_index" in d and (d.slice_index >= 0).any() and d.groupby("patient").slice_index.nunique().max() > 1:
            ref = d[d.slice_index == d.case_max_slice]
            # label-free choice: per patient, the slice with the highest SMCD candidate score
            sm = d[d.method == "SMCD"]
            pick = sm.loc[sm.groupby("patient").score.idxmax(), ["patient", "slice_index"]]
            lf = d.merge(pick, on=["patient", "slice_index"])
            hit = lf[lf.method == "SMCD"]
            R["label_free"] = dict(n=int(len(hit)), tumour_on_chosen_slice=float((hit.gt_area > 0).mean()),
                                   chosen_is_max_slice=float((hit.slice_index == hit.case_max_slice).mean()),
                                   median_slice_offset=float((hit.slice_index - hit.case_max_slice).abs().median()))
            tex2 = summarise(lf, f"Secondary analysis: frozen configurations on the independent cohort with label-free slice selection. Per patient, the axial slice with the highest simplified-MCD candidate score is used, and all methods are scored against the reference on that slice (a chosen slice without tumour scores Dice 0 if the mask is non-empty and 1 if it is empty). $p$-values are Holm-adjusted within this table for reference; these comparisons are not part of the primary family.",
                             "tab:frozen_indep_lf", R, "independent_label_free")
            open(os.path.join(a.tables, f"tab_frozen_{a.tag}_labelfree.tex"), "w").write(tex2)
        else:
            ref = d
        ref = ref[ref.has_tumour == 1]
        tex = summarise(ref, f"Frozen configurations ({cells}; chosen on BraTS~2021 calibration patients only, before this cohort was evaluated) on an independent cohort, reference-selected largest-tumour slice. Primary comparisons Holm-corrected as one family of four; others exploratory. Net better: share of patients improved minus share worsened (all patients). $r_{{rb}}$: on patients whose Dice changed (their number in brackets).",
                        "tab:frozen_indep", R, "independent_ref_slice")
        exploratory(ref, R, "independent_ref_slice")
        open(os.path.join(a.tables, f"tab_frozen_{a.tag}.tex"), "w").write(tex)
    json.dump(R, open(os.path.join(a.tables, f"frozen_{a.tag}.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
