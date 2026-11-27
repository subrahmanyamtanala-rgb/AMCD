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


def ci(x, rng=None):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(int(hashlib.md5(np.round(x, 10).tobytes()).hexdigest()[:8], 16))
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
                   assd=float(g.assd.mean()), assd_med=float(g.assd.median()), runtime=float(g.runtime.mean()),
                   n=int(len(g)), n_boundary=int(g.hd95.notna().sum()))
        if m == "CAL8":
            dtxt, rtxt = "--", "--"
        else:
            dd = (piv[m] - piv["CAL8"]).dropna()
            dm, dl, dh = ci(dd, rng)
            row.update(delta=dm, dlo=dl, dhi=dh, rbc=rbc(dd.values), p_holm=adj.get(m))
            dtxt = f"{dm:+.3f} [{dl:+.3f}, {dh:+.3f}]"
            rtxt = f"{row['rbc']:+.2f}"
        out[m] = row
        body.append(f"{LAB.get(m, m)} & {len(g)} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & "
                    f"{g.sensitivity.mean():.3f} & {g.precision.mean():.3f} & {g.hd95.median():.1f} & "
                    f"{g.assd.median():.1f} & {dtxt} & {rtxt} & {fp(adj.get(m))} & {g.runtime.mean():.2f} \\\\")
        if m == "CAL8":
            body.append(r"\midrule")
    R[key] = out
    tex = "\n".join([r"\begin{table*}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                     r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
                     r"\begin{tabular}{lccccccccccc}", r"\toprule",
                     r"Variant & $n$ & Mean Dice [95\% CI] & Median & Sens. & Prec. & HD95 & ASSD & $\Delta$Dice [95\% CI] & $r_{rb}$ & $p$ (Holm) & Time (s) \\",
                     r" & & & & & & \multicolumn{2}{c}{(median, mm)} & & & & \\",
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


def iters_table(path, rng, R):
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[(d.has_tumour == 1)]
    t = d[~is_cal(d)]
    body, out = [], {}
    order = sorted(t.method.unique(), key=lambda m: int(m.split("N")[-1]) if "-N" in m else 36)
    for m in order:
        g = t[t.method == m]
        mu, lo, hi = ci(g.dice, rng)
        n = int(m.split("N")[-1]) if "-N" in m else 36
        stab = rel = np.nan
        if "mgac_stable_iter" in g:
            stab = float((g.mgac_stable_iter >= 0).mean())
            rel = float((g.mgac_last_change / g.mgac_area.clip(lower=1)).median())
        out[m] = dict(N=n, dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), hd95_med=float(g.hd95.median()),
                      assd_med=float(g.assd.median()), runtime=float(g.runtime.mean()), frac_stable=stab,
                      last_change_rel_median=rel, n=int(len(g)))
        body.append(f"{n}{' (rule)' if m == 'CAL8' else ''} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & "
                    f"{g.hd95.median():.1f} & {g.assd.median():.1f} & {100 * stab:.0f} & {100 * rel:.2f} & {g.runtime.mean():.2f} \\\\")
    R["iters8"] = out
    return "\n".join([r"\begin{table}[t]", r"\centering",
                      r"\caption{MGAC iteration budget at $(8,1)$ on the BraTS test patients (the published rule gives $N=36$ at this operating point).}",
                      r"\label{tab:iters}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccccc}", r"\toprule",
                      r"$N$ & Dice [95\% CI] & Median & HD95 & ASSD & Stable & Last change & Time (s) \\",
                      r" & & & (mm) & (mm) & (\%) & (\% area) & \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def resolution_table(results, rng, R):
    body, out = [], {}
    for f in ("0.5", "0.75", "1.5", "2"):
        p = os.path.join(results, f"brats_res{f}", "per_slice.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d.has_tumour == 1]
        t = d[~is_cal(d)]
        for m in ("CAL8-px", "CAL8-mm", "CAL8-mm-rc"):
            g = t[t.method == m]
            if g.empty:
                continue
            mu, lo, hi = ci(g.dice, rng)
            out[f"{f}_{m}"] = dict(dice=mu, lo=lo, hi=hi, r_o=int(g.r_o.iloc[0]), r_c=int(g.r_c.iloc[0]))
            body.append(f"{1 / float(f):.2f} & {m.replace('CAL8-', '')} & $({int(g.r_o.iloc[0])},{int(g.r_c.iloc[0])})$ & {mu:.3f} [{lo:.3f}, {hi:.3f}] \\\\")
        body.append(r"\midrule")
    R["resolution"] = out
    if not body:
        return None
    return "\n".join([r"\begin{table}[t]", r"\centering",
                      r"\caption{Resolution test on resampled BraTS test slices: radius kept at 8~px (px) versus converted to 8~mm (mm; mm-rc also scales $r_c$). Reference at 1~mm: Table~\ref{tab:main}.}",
                      r"\label{tab:res}", r"\footnotesize", r"\begin{tabular}{lccc}", r"\toprule",
                      r"Spacing (mm) & Radius rule & $(r_o,r_c)$ & Dice [95\% CI] \\", r"\midrule", *body[:-1],
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def shape_analysis(results, R):
    """Which tumour descriptor best predicts the per-patient best radius, and does an
    inscribed-radius rule (coefficient chosen on calibration patients) beat R_eq/4?"""
    from scipy.stats import spearmanr
    sp = os.path.join(results, "brats_shape", "shape.csv")
    if not os.path.exists(sp):
        return
    sh = pd.read_csv(sp).set_index("id")
    g = pd.read_csv(os.path.join(results, "brats_grid", "per_slice.csv"))
    r = pd.read_csv(os.path.join(results, "brats_rev2", "per_slice.csv"))
    d = pd.concat([g[g.method.str.match(r"^G\d\d$")], r[r.method.str.match(r"^R\d\d$") & (r.method != "R06")]],
                  ignore_index=True)
    d = d[d.has_tumour == 1].reset_index(drop=True)
    d["ro"] = np.where(d.method.str.startswith("G"), d.method.str[1:-1], d.method.str[1:]).astype(int)
    d["rc"] = np.where(d.method.str.startswith("G"), d.method.str[-1], "1").astype(int)
    opt = d.loc[d.groupby("id").dice.idxmax()].set_index("id").join(sh.drop(columns=["patient"]), how="inner")
    cols = ["r_eq", "r_inscribed", "r_mean_thickness", "major_axis", "minor_axis", "elongation", "solidity", "n_components"]
    R["shape_rho"] = {c: float(spearmanr(opt.ro, opt[c]).correlation) for c in cols}
    # rule r_o = round(alpha * descriptor) restricted to r_c = 1 cells; alpha chosen on calibration patients
    rc1 = d[d.rc == 1].pivot(index="id", columns="ro", values="dice")
    avail = np.array(sorted(rc1.columns))
    ids = rc1.index.intersection(sh.index)
    calmask = pd.Series(sh.loc[ids, "patient"].astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) < 20, index=ids)
    res = {}
    if calmask.sum() == 0 or (~calmask).sum() == 0:
        R["shape_rules"] = "skipped: calibration or test split empty"
        return
    for desc in ("r_eq", "r_inscribed", "r_mean_thickness", "minor_axis"):
        best = None
        for alpha in np.round(np.arange(0.05, 1.5, 0.025), 3):
            ro = np.clip(np.round(alpha * sh.loc[ids, desc].values), avail.min(), avail.max())
            ro = avail[np.abs(avail[None, :] - ro[:, None]).argmin(axis=1)]
            v = rc1.loc[ids].values[np.arange(len(ids)), np.searchsorted(avail, ro)]
            cd = v[calmask.values].mean()
            if best is None or cd > best[0]:
                best = (cd, alpha, v)
        res[desc] = dict(alpha=float(best[1]), cal=float(best[0]), test=float(best[2][~calmask.values].mean()))
    R["shape_rules"] = res


def rg_table(path, rng, R):
    """Region-growing tolerance/smoothing sweep: setting chosen on calibration patients,
    then compared paired with the calibrated MCD on the test patients."""
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[d.has_tumour == 1]
    cal, t = d[is_cal(d)], d[~is_cal(d)]
    rg = [m for m in d.method.unique() if m.startswith("RG-")]
    calm = cal[cal.method.isin(rg)].groupby("method").dice.mean()
    best = calm.idxmax()
    piv = t.pivot(index="id", columns="method", values="dice")
    grid = t[t.method.isin(rg)].groupby("method").dice.mean()
    out = dict(best_on_cal=best, cal_dice=float(calm[best]), grid_test=grid.round(4).to_dict(),
               test_range=[float(grid.min()), float(grid.max())])
    body = []
    for m, name in (("RG-k1.50-s2", "Region growing, published setting ($1.5\\sigma_B$, $\\sigma=2$)"),
                    (best, "Region growing, calibrated ($k={}$, $\\sigma={}$)".format(*[float(x[1:]) for x in best.split("-")[1:]])), ("CAL8", "Calibrated MCD $(8,1)$")):
        g = t[t.method == m]
        mu, lo, hi = ci(g.dice, rng)
        dd = (piv["CAL8"] - piv[m]).dropna()
        row = dict(dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), hd95_med=float(g.hd95.median()),
                   assd_med=float(g.assd.median()), n=int(len(g)))
        txt = "--"
        if m != "CAL8":
            dm, dl, dh = ci(dd, rng)
            p = wilcoxon(dd[dd != 0]).pvalue
            row.update(mcd_minus=dm, lo_d=dl, hi_d=dh, rbc=rbc(dd.values), p=float(p))
            txt = f"{dm:+.3f} [{dl:+.3f}, {dh:+.3f}] & {rbc(dd.values):+.2f} & {fp(p)}"
        else:
            txt = "-- & -- & --"
        out[m] = row
        body.append(f"{name} & {len(g)} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & {g.hd95.median():.1f} & {txt} \\\\")
    R["rg8"] = out
    return "\n".join([r"\begin{table*}[t]", r"\centering",
                      r"\caption{Region growing with its tolerance ($k\,\sigma_B$, $k\in\{0.5,\dots,3\}$) and smoothing ($\sigma\in\{1,2,3\}$) chosen on the calibration patients, against the calibrated MCD on the BraTS test patients. $\Delta$: MCD minus region growing, paired.}",
                      r"\label{tab:rg8}", r"\footnotesize", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccccccc}", r"\toprule",
                      r"Method & $n$ & Dice [95\% CI] & Median & HD95 (median, mm) & $\Delta$Dice [95\% CI] & $r_{rb}$ & $p$ \\",
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]) + "\n"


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
    p = os.path.join(a.results, "brats_iters8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_iters.tex"), "w").write(iters_table(p, rng, R))
    p = os.path.join(a.results, "brats_rg8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_rg8.tex"), "w").write(rg_table(p, rng, R))
    t = resolution_table(a.results, rng, R)
    if t:
        open(os.path.join(a.tables, "tab_res.tex"), "w").write(t)
    shape_analysis(a.results, R)
    json.dump(R, open(os.path.join(a.tables, "review3.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
