#!/usr/bin/env python3
"""Third-review analyses at the calibrated operating point (r_o, r_c) = (8, 1).

Inputs (per_slice.csv in each folder, from run_revision3.sh):
  results/brats_ablate8   --suite ablate8   component ablations
  results/brats_sens8     --suite sens8     parameter sensitivity
  results/brats_cal8      --suite cal8      calibrated configuration incl. tumour-free slices (detection)

All comparisons on the BraTS test patients (same MD5 hash split as the paper).

python scripts/analyse_review3.py --results results --tables out/tables
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

B, SEED = 2000, 0
LAB = {"CAL8": r"\textbf{Calibrated MCD} $(8,1)$", "CAL8-noRecon": "plain opening/closing (no reconstruction)",
       "CAL8-noMGAC": "no MGAC refinement (seed only)", "CAL8-singleGrad": "single-scale $3\\times3$ gradient",
       "CAL8-noCLAHE": "no CLAHE", "CAL8-noDiffusion": "no Perona--Malik diffusion",
       "CAL8-largestComp": "largest component instead of cue score", "CAL8-rc2": "closing radius $r_c=2$",
       "CAL8-rc3": "closing radius $r_c=3$", "S-clahe0.005": "CLAHE clip 0.005", "S-clahe0.02": "CLAHE clip 0.02",
       "S-clahe0.03": "CLAHE clip 0.03", "S-otsu3fixed": "always 3 Otsu classes", "S-otsu4fixed": "always 4 Otsu classes",
       "S-minarea0.001": "min.\\ component area $0.001|B|$", "S-minarea0.004": "min.\\ component area $0.004|B|$",
       "S-theta30": "balloon threshold $Q_{0.30}$", "S-theta50": "balloon threshold $Q_{0.50}$",
       "S-iter0.5": "MGAC iterations $\\times0.5$", "S-iter2": "MGAC iterations $\\times2$",
       "S-wEqual": "equal cue weights", "S-wContrast": "contrast cue only"}


def is_cal(df):
    return df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) < 20


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rbc(d):
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()) if len(d) else 0.0


def holm(pv):
    out, run = {}, 0.0
    ks = sorted([k for k in pv if not np.isnan(pv[k])], key=pv.get)
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * pv[k]))
        out[k] = run
    return out


def fp(p):
    return "--" if p is None or np.isnan(p) else (r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}")


def compare(path, rng, caption, label, R, key):
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[(d.has_tumour == 1)]
    t = d[~is_cal(d)]
    piv = t.pivot(index="id", columns="method", values="dice")
    meths = ["CAL8"] + [m for m in piv.columns if m != "CAL8"]
    pv = {}
    for m in meths[1:]:
        dd = (piv[m] - piv["CAL8"]).dropna()
        pv[m] = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() >= 5 else np.nan
    adj = holm(pv)
    body, out = [], {}
    for m in meths:
        g = t[t.method == m]
        mu, lo, hi = ci(g.dice, rng)
        row = dict(dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), sens=float(g.sensitivity.mean()),
                   prec=float(g.precision.mean()), hd95=float(g.hd95.mean()), hd95_med=float(g.hd95.median()),
                   n=int(len(g)))
        if m == "CAL8":
            dtxt = "--"
        else:
            dd = (piv[m] - piv["CAL8"]).dropna()
            dm, dl, dh = ci(dd, rng)
            row.update(delta=dm, dlo=dl, dhi=dh, rbc=rbc(dd.values), p_holm=adj.get(m))
            dtxt = f"{dm:+.3f} [{dl:+.3f}, {dh:+.3f}]"
        out[m] = row
        body.append(f"{LAB.get(m, m)} & {mu:.3f} & {g.dice.median():.3f} & {g.sensitivity.mean():.3f} & "
                    f"{g.precision.mean():.3f} & {g.hd95.median():.1f} & {dtxt} & {fp(adj.get(m))} \\\\")
        if m == "CAL8":
            body.append(r"\midrule")
    R[key] = out
    tex = "\n".join([r"\begin{table*}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                     r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
                     r"\begin{tabular}{lccccccc}", r"\toprule",
                     r"Variant & Mean Dice & Median & Sens. & Prec. & HD95 (median, mm) & $\Delta$Dice [95\% CI] & $p$ (Holm) \\",
                     r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return tex + "\n"


def detection(path, rng, R):
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[d.method == "CAL8"]
    c, t = d[is_cal(d)], d[~is_cal(d)]
    taus = np.linspace(0.3, 0.95, 66)
    j = [((c.score >= u) & (c.has_tumour == 1)).sum() / max((c.has_tumour == 1).sum(), 1)
         + ((c.score < u) & (c.has_tumour == 0)).sum() / max((c.has_tumour == 0).sum(), 1) - 1 for u in taus]
    tau = float(taus[int(np.argmax(j))])
    y, s = t.has_tumour.values, t.score.values
    pr = s >= tau
    tp, tn = int((pr & (y == 1)).sum()), int((~pr & (y == 0)).sum())
    fp_, fn = int((pr & (y == 0)).sum()), int((~pr & (y == 1)).sum())
    up = t.patient.unique()
    grp = {p: v for p, v in t.groupby("patient")}
    bs = []
    for _ in range(B):
        x = pd.concat([grp[p] for p in rng.choice(up, len(up))])
        if x.has_tumour.nunique() == 2:
            bs.append(roc_auc_score(x.has_tumour, x.score))
    R["det_cal8"] = dict(tau=tau, auc=float(roc_auc_score(y, s)), auc_lo=float(np.percentile(bs, 2.5)),
                         auc_hi=float(np.percentile(bs, 97.5)), ap=float(average_precision_score(y, s)),
                         acc=(tp + tn) / len(y), sens=tp / (tp + fn), spec=tn / (tn + fp_),
                         tp=tp, fn=fn, fp=fp_, tn=tn, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    rng = np.random.default_rng(SEED)
    R = {}
    p = os.path.join(a.results, "brats_ablate8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_ablate8.tex"), "w").write(compare(
            p, rng, "Component ablations at the calibrated operating point on the BraTS test patients. $\\Delta$Dice: variant minus calibrated MCD, paired, with bootstrap 95\\% CI; $p$: Holm-corrected paired Wilcoxon within this table.",
            "tab:ablate8", R, "ablate8"))
    p = os.path.join(a.results, "brats_sens8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_sens8.tex"), "w").write(compare(
            p, rng, "Sensitivity of the calibrated MCD to its fixed parameters on the BraTS test patients (one parameter changed at a time). Columns as in Table~\\ref{tab:ablate8}.",
            "tab:sens8", R, "sens8"))
    p = os.path.join(a.results, "brats_cal8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        detection(p, rng, R)
    json.dump(R, open(os.path.join(a.tables, "review3.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
