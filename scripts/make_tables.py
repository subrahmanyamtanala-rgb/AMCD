#!/usr/bin/env python3
"""Summarise per_slice.csv files into the LaTeX tables that the manuscript
\\input{}s. Overwrites the placeholder tables in manuscript/tables/.

python scripts/make_tables.py --figshare results/figshare --brats results/brats \
       --tables ../manuscript/tables
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

MAIN = ["Otsu+Morph", "K-means", "FCM", "Chan-Vese", "Watershed", "RegionGrow", "AMCD"]
ABL = ["A1-fixedSE", "A2-noRecon", "A3-noRefine", "A4-singleGrad", "A5-noAsym", "AMCD"]
COLS = ["dice", "jaccard", "sensitivity", "precision", "hd95", "assd"]


def ms(x, d=3):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return f"{x.mean():.{d}f} $\\pm$ {x.std():.{d}f}" if len(x) else "--"


def seg_table(df, methods, caption, label, d=3, unit="px/mm"):
    pos = df[df.has_tumour == 1]
    lines = [r"\begin{table*}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
             f"Method & Dice & Jaccard & Sensitivity & Precision & HD95 ({unit}) & ASSD ({unit}) \\\\",
             r"\midrule"]
    for m in methods:
        g = pos[pos.method == m]
        if g.empty:
            continue
        cells = [ms(g[c], d if c not in ("hd95", "assd") else 2) for c in COLS]
        name = r"\textbf{AMCD (proposed)}" if m == "AMCD" else m
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines)


def type_table(df):
    pos = df[(df.has_tumour == 1) & (df.method == "AMCD")]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{AMCD on the Figshare dataset by tumour type (mean $\pm$ SD).}",
             r"\label{tab:type}", r"\small", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Type & $n$ & Dice & Jaccard & HD95 (px) \\", r"\midrule"]
    for t, g in pos.groupby("label"):
        lines.append(f"{t.capitalize()} & {len(g)} & {ms(g.dice)} & {ms(g.jaccard)} & {ms(g.hd95, 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def wilcoxon_table(dfs):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Paired Wilcoxon signed-rank tests on per-slice Dice (AMCD vs.\ baseline); $p$-values, Holm-corrected.}",
             r"\label{tab:wilcoxon}", r"\small", r"\begin{tabular}{lcc}", r"\toprule",
             r"Baseline & Figshare & BraTS \\", r"\midrule"]
    res = {}
    for name, df in dfs.items():
        pos = df[df.has_tumour == 1]
        a = pos[pos.method == "AMCD"].set_index("id").dice
        ps = {}
        for m in MAIN[:-1]:
            b = pos[pos.method == m].set_index("id").dice
            j = a.index.intersection(b.index)
            if len(j) > 10:
                ps[m] = wilcoxon(a[j], b[j]).pvalue
        order = sorted(ps, key=ps.get)  # Holm
        k = len(order)
        adj, run = {}, 0.0
        for i, m in enumerate(order):
            run = max(run, min(1.0, (k - i) * ps[m]))
            adj[m] = run
        res[name] = adj
    for m in MAIN[:-1]:
        cells = []
        for name in ("figshare", "brats"):
            p = res.get(name, {}).get(m)
            cells.append("--" if p is None else (r"$<10^{-4}$" if p < 1e-4 else f"{p:.4f}"))
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def detection_table(df, calib_frac=0.2):
    d = df[df.method == "AMCD"].copy()
    if d.has_tumour.nunique() < 2:
        return None
    h = d.patient.apply(lambda p: int(hashlib.md5(str(p).encode()).hexdigest(), 16) % 100)
    cal, test = d[h < calib_frac * 100], d[h >= calib_frac * 100]
    taus = np.linspace(0.3, 0.95, 66)
    j = [((cal.score >= t) & (cal.has_tumour == 1)).sum() / max((cal.has_tumour == 1).sum(), 1)
         + ((cal.score < t) & (cal.has_tumour == 0)).sum() / max((cal.has_tumour == 0).sum(), 1) - 1
         for t in taus]
    tau = float(taus[int(np.argmax(j))])
    y, s = test.has_tumour.values, test.score.values
    pred = s >= tau
    tp, tn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    fp, fn = ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    auc = roc_auc_score(y, s)
    lines = [r"\begin{table}[t]", r"\centering",
             f"\\caption{{Slice-level tumour detection on BraTS (test patients; $\\tau={tau:.2f}$ chosen on a {int(calib_frac*100)}\\% patient-wise calibration split).}}",
             r"\label{tab:detection}", r"\small", r"\begin{tabular}{lc}", r"\toprule",
             r"Metric & Value \\", r"\midrule",
             f"AUC & {auc:.3f} \\\\", f"Accuracy & {(tp+tn)/len(y):.3f} \\\\",
             f"Sensitivity & {tp/max(tp+fn,1):.3f} \\\\", f"Specificity & {tn/max(tn+fp,1):.3f} \\\\",
             f"Test slices (pos/neg) & {(y==1).sum()}/{(y==0).sum()} \\\\",
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def runtime_table(dfs):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Mean CPU time per slice (s).}", r"\label{tab:runtime}", r"\small",
             r"\begin{tabular}{lcc}", r"\toprule", r"Method & Figshare & BraTS \\", r"\midrule"]
    for m in MAIN:
        cells = []
        for name in ("figshare", "brats"):
            df = dfs.get(name)
            g = df[df.method == m].runtime if df is not None else pd.Series(dtype=float)
            cells.append(f"{g.mean():.2f}" if len(g) else "--")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figshare")
    ap.add_argument("--brats")
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    dfs = {}
    for name, p in (("figshare", a.figshare), ("brats", a.brats)):
        if p:
            dfs[name] = pd.read_csv(os.path.join(p, "per_slice.csv"))
    W = lambda f, s: open(os.path.join(a.tables, f), "w").write(s + "\n")
    if "figshare" in dfs:
        W("tab_main_figshare.tex", seg_table(dfs["figshare"], MAIN,
          "Segmentation results on the Figshare T1c dataset (mean $\\pm$ SD; distances in pixels).", "tab:main_figshare", unit="px"))
        W("tab_type.tex", type_table(dfs["figshare"]))
        W("tab_ablation.tex", seg_table(dfs["figshare"], ABL,
          "Ablation study on the Figshare dataset.", "tab:ablation", unit="px"))
    if "brats" in dfs:
        W("tab_main_brats.tex", seg_table(dfs["brats"], MAIN,
          "Whole-tumour segmentation on BraTS FLAIR slices (mean $\\pm$ SD; distances in mm).", "tab:main_brats", unit="mm"))
        t = detection_table(dfs["brats"])
        if t:
            W("tab_detection.tex", t)
    if dfs:
        W("tab_wilcoxon.tex", wilcoxon_table(dfs))
        W("tab_runtime.tex", runtime_table(dfs))
        for name, df in dfs.items():
            df.groupby("method")[COLS + ["runtime"]].agg(["mean", "std"]).to_csv(
                os.path.join(a.tables, f"summary_{name}.csv"))
    print("tables written to", os.path.abspath(a.tables))


if __name__ == "__main__":
    main()
