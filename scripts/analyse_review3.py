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
       "CAL8-largestComp": "largest component instead of cue score", "CAL8-rc2": "candidate-cleaning radius $r_c=2$",
       "CAL8-rc3": "candidate-cleaning radius $r_c=3$", "S-clahe0.005": "CLAHE clip 0.005", "S-clahe0.02": "CLAHE clip 0.02",
       "S-clahe0.03": "CLAHE clip 0.03", "S-otsu3fixed": "always 3 Otsu classes", "S-otsu4fixed": "always 4 Otsu classes",
       "S-minarea0.001": "min.\\ component area $0.001|B|$", "S-minarea0.004": "min.\\ component area $0.004|B|$",
       "S-theta30": "balloon threshold $Q_{0.30}$", "S-theta50": "balloon threshold $Q_{0.50}$",
       "S-iter0.5": "MGAC iterations $\\times0.5$", "S-iter2": "MGAC iterations $\\times2$",
       "S-wEqual": "equal cue weights", "S-wContrast": "contrast cue only"}


def is_cal(df):
    return df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) < 20


def ci(x, rng=None):
    """Mean with bootstrap 95% CI. The resampling seed is derived from the values in
    patient order, so the same result has the same interval in every table."""
    if isinstance(x, pd.Series):
        x = x.sort_index()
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


def compare(path, rng, caption, label, R, key, show_time=True):
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[(d.has_tumour == 1)]
    t = d[~is_cal(d)]
    calm = d[is_cal(d)].groupby("method").dice.mean()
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
        mu, lo, hi = ci(g.set_index('id').dice, rng)
        row = dict(dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), sens=float(g.sensitivity.mean()),
                   prec=float(g.precision.mean()), hd95=float(g.hd95.mean()), hd95_med=float(g.hd95.median()),
                   assd=float(g.assd.mean()), assd_med=float(g.assd.median()), runtime=float(g.runtime.mean()),
                   n=int(len(g)), n_boundary=int(g.hd95.notna().sum()), cal_dice=float(calm.get(m, np.nan)))
        if m == "CAL8":
            dtxt, rtxt, ntxt = "--", "--", "-- & --"
        else:
            dd = (piv[m] - piv["CAL8"]).dropna()
            dm, dl, dh = ci(dd, rng)
            row.update(delta=dm, dlo=dl, dhi=dh, rbc=rbc(dd.values), p_holm=adj.get(m))
            dtxt = f"{dm:+.3f} [{dl:+.3f}, {dh:+.3f}]"
            rtxt = f"{row['rbc']:+.2f}"
            row["n_changed"] = int((dd.abs() > 1e-12).sum())
            nb, nbl, nbh = ci(np.sign(dd.where(dd.abs() > 1e-12, 0.0)))
            row.update(net_better=nb, net_better_lo=nbl, net_better_hi=nbh)
            ntxt = f"{nb:+.2f} [{nbl:+.2f}, {nbh:+.2f}] & {row['n_changed']}"
        out[m] = row
        tt = f" & {g.runtime.mean():.2f}" if show_time else ""
        body.append(f"{LAB.get(m, m)} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & "
                    f"{g.hd95.median():.1f} & "
                    f"{g.assd.median():.1f} & {dtxt} & {ntxt} & {rtxt} & {fp(adj.get(m))} & {calm.get(m, np.nan):.3f}{tt} \\\\")
        if m == "CAL8":
            body.append(r"\midrule")
    R[key] = out
    tex = "\n".join([r"\begin{sidewaystable}", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                     r"\small", r"\setlength{\tabcolsep}{4pt}",
                     r"\resizebox{\textheight}{!}{%", r"\begin{tabular}{l" + "c" * (11 if show_time else 10) + "}", r"\toprule",
                     r" & \multicolumn{6}{c}{All test patients ($n=988$)} & \multicolumn{3}{c}{Patients whose Dice changed} & Cal. ($n=263$)" + (" &" if show_time else "") + r" \\",
                     r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-11}",
                     r"Variant & Mean Dice [95\% CI] & Median & HD95 & ASSD & $\Delta$Dice [95\% CI] & Net better [95\% CI] & $n$ & $r_{rb}$ & $p$ (Holm) & Mean Dice" + (r" & Time (s)" if show_time else "") + r" \\",
                     r" & & & (mm) & (mm) & & & & & & \\" if not show_time else r" & & & (mm) & (mm) & & & & & & & \\",
                     r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{sidewaystable}"])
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
    rng = np.random.default_rng(int(hashlib.md5(np.round(s, 10).tobytes()).hexdigest()[:8], 16))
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
        mu, lo, hi = ci(g.set_index('id').dice, rng)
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
            mu, lo, hi = ci(g.set_index('id').dice, rng)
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
        mu, lo, hi = ci(g.set_index('id').dice, rng)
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


def clahe_tertiles(results, rng, R):
    """Exploratory: CLAHE variants against both region-growing settings within the
    tumour-area tertiles used in the scale paper (edges from the test patients)."""
    fr = []
    for sub, keep in (("brats_ablate8", ("CAL8", "CAL8-noCLAHE")), ("brats_sens8", ("S-clahe0.005",)),
                      ("brats_rg8", ("RG-k1.50-s2", None))):
        p = os.path.join(results, sub, "per_slice.csv")
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p)
        d = d[d.has_tumour == 1]
        if sub == "brats_rg8":
            best = R.get("rg8", {}).get("best_on_cal", "RG-k2.00-s2")
            keep = ("RG-k1.50-s2", best)
        fr.append(d[d.method.isin(keep)])
    d = pd.concat(fr, ignore_index=True)
    t = d[~is_cal(d)]
    piv = t.pivot(index="id", columns="method", values="dice")
    area = t[t.method == "CAL8"].set_index("id").gt_area
    edges = np.quantile(area, [0, 1 / 3, 2 / 3, 1])
    tert = pd.cut(area, edges, labels=["Small", "Medium", "Large"], include_lowest=True)
    best = [c for c in piv.columns if c.startswith("RG-") and c != "RG-k1.50-s2"][0]
    cols = [("CAL8", "MCD, CLAHE 0.01"), ("S-clahe0.005", "MCD, CLAHE 0.005"), ("CAL8-noCLAHE", "MCD, no CLAHE"),
            ("RG-k1.50-s2", "RG, default"), (best, "RG, calibrated")]
    out = {"edges": [float(e) for e in edges]}
    groups = ["Small", "Medium", "Large"]
    idx = {tt: tert[tert == tt].index for tt in groups}
    rows_d, rows_m = [], []
    for m, name in cols:
        cells = []
        for tt in groups:
            mu, lo, hi = ci(piv.loc[idx[tt], m])
            out[f"{tt}_{m}"] = dict(dice=mu, lo=lo, hi=hi, n=int(len(idx[tt])))
            cells.append(f"{mu:.3f} [{lo:.3f}, {hi:.3f}]")
        rows_m.append(f"{name} & " + " & ".join(cells) + r" \\")
    for ref, name in (("RG-k1.50-s2", "RG, default"), (best, "RG, calibrated"), ("CAL8", "MCD, CLAHE 0.01")):
        cells = []
        for tt in groups:
            dd = (piv.loc[idx[tt], "CAL8-noCLAHE"] - piv.loc[idx[tt], ref]).dropna()
            dm, dl, dh = ci(dd)
            p = float(wilcoxon(dd[dd != 0]).pvalue)
            out[f"{tt}_noCLAHE_minus_{ref}"] = dict(delta=dm, lo=dl, hi=dh, rbc=rbc(dd.values), p=p)
            cells.append(f"{dm:+.3f} [{dl:+.3f}, {dh:+.3f}]; {fp(p)}")
        rows_d.append(f"\\quad {name} & " + " & ".join(cells) + r" \\")
    for tt in groups:
        dd = (piv.loc[idx[tt], "CAL8"] - piv.loc[idx[tt], best]).dropna()
        dm, dl, dh = ci(dd)
        out[f"{tt}_CAL8_minus_{best}"] = dict(delta=dm, lo=dl, hi=dh, rbc=rbc(dd.values), p=float(wilcoxon(dd[dd != 0]).pvalue))
    R["clahe_tertiles"] = out
    n = {tt: len(idx[tt]) for tt in groups}
    return "\n".join([r"\begin{table}[t]", r"\centering",
                      f"\\caption{{Exploratory: Dice within tumour-area tertiles of the test patients (boundaries {edges[1]:.0f} and {edges[2]:.0f}~mm$^2$, as in Table~\\ref{{tab:size_stats}}) for the calibrated MCD $(8,1)$ with CLAHE clip limit 0.01 (as reported), 0.005 or without CLAHE, and for region growing (RG) with the default and the calibrated tolerance. Lower block: paired differences of the MCD without CLAHE; bootstrap 95\\% CI; uncorrected paired Wilcoxon $p$. The radius was not re-calibrated without CLAHE.}}",
                      r"\label{tab:clahe_tert}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
                      r"\begin{tabular}{lccc}", r"\toprule",
                      f"Method & Small ($n={n['Small']}$) & Medium ($n={n['Medium']}$) & Large ($n={n['Large']}$) \\\\",
                      r"\midrule", *rows_m, r"\midrule", r"MCD without CLAHE minus \dots & & & \\", *rows_d,
                      r"\bottomrule", r"\end{tabular}}", r"\end{table}"]) + "\n"


def ncgrid_table(path, rng, R):
    """Radius grid without CLAHE: cell chosen on calibration patients (rule fixed before
    the run), then compared paired on the test patients."""
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[d.has_tumour == 1]
    cal, t = d[is_cal(d)], d[~is_cal(d)]
    cells = sorted(m for m in d.method.unique() if m.startswith("NC"))
    cm = cal[cal.method.isin(cells)].groupby("method").dice.mean()
    best = sorted(cells, key=lambda m: (-round(cm[m], 6), int(m[2:4]), int(m[4])))[0]
    tm = t[t.method.isin(cells)].groupby("method").dice.mean()
    piv = t.pivot(index="id", columns="method", values="dice")
    g = t[t.method == best].set_index("id")
    mu, lo, hi = ci(g.dice)
    dd = (piv[best] - piv["CAL8"]).dropna()
    dm, dl, dh = ci(dd)
    out = dict(best=best, r_o=int(best[2:4]), r_c=int(best[4]), cal_dice=float(cm[best]), dice=mu, lo=lo, hi=hi,
               median=float(g.dice.median()), hd95_med=float(g.hd95.median()), assd_med=float(g.assd.median()),
               minus_cal8=dm, minus_cal8_lo=dl, minus_cal8_hi=dh, rbc=rbc(dd.values),
               p=float(wilcoxon(dd[dd != 0]).pvalue), grid_cal=cm.round(4).to_dict(), grid_test=tm.round(4).to_dict())
    R["ncgrid"] = out
    ros, rcs = (4, 6, 8, 10, 12, 16), (1, 2, 3)
    body = []
    for rc in rcs:
        row = []
        for ro in ros:
            m = f"NC{ro:02d}{rc}"
            txt = f"{cm[m]:.3f} / {tm[m]:.3f}"
            row.append(r"\textbf{" + txt + "}" if m == best else txt)
        body.append(f"$r_c={rc}$ & " + " & ".join(row) + r" \\")
    return "\n".join([r"\begin{table*}[t]", r"\centering",
                      f"\\caption{{Radius grid without CLAHE: mean Dice on calibration / test patients. The cell in bold has the highest calibration mean (rule fixed before the run) and reaches a test Dice of {mu:.3f} [{lo:.3f}, {hi:.3f}], {dm:+.3f} [{dl:+.3f}, {dh:+.3f}] against the calibrated MCD with CLAHE (paired). The decision to examine this grid followed test-patient ablation results.}}",
                      r"\label{tab:ncgrid}", r"\footnotesize", r"\begin{tabular}{l" + "c" * len(ros) + "}", r"\toprule",
                      " & " + " & ".join(f"$r_o={ro}$" for ro in ros) + r" \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}", r"\end{table*}"]) + "\n"


def simp_grid_table(path, fz_path, R):
    """Calibration grid of the two CLAHE-free pipelines (--suite simp): calibration / test
    mean Dice per cell; the frozen cell (scripts/freeze_configs.py) in bold."""
    d = pd.read_csv(os.path.join(path, "per_slice.csv"))
    d = d[d.has_tumour == 1]
    cal, t = d[is_cal(d)], d[~is_cal(d)]
    fz = json.load(open(fz_path))
    ros, rcs = (4, 6, 8, 10, 12, 16), (1, 2, 3)
    body, out = [], {}
    for key, pre, name in (("MCD-noCLAHE", "NC", "MCD without CLAHE"), ("SMCD", "SP", "Simplified MCD")):
        cm = cal[cal.method.str.startswith(pre)].groupby("method").dice.mean()
        tm = t[t.method.str.startswith(pre)].groupby("method").dice.mean()
        tbest = sorted(tm.index, key=lambda c: (-round(tm[c], 6), int(c[2:4]), int(c[4])))[0]
        out[key] = dict(frozen=fz[key]["cell"], cal=cm.round(4).to_dict(), test=tm.round(4).to_dict(), test_best=tbest)
        body.append(r"\multicolumn{7}{l}{\emph{" + name + r"}} \\")
        for rc in rcs:
            row = []
            for ro in ros:
                m = f"{pre}{ro:02d}{rc}"
                txt = f"{cm[m]:.3f} / {tm[m]:.3f}"
                row.append(r"\textbf{" + txt + "}" if m == fz[key]["cell"] else txt)
            body.append(f"\\quad $r_c={rc}$ & " + " & ".join(row) + r" \\")
    R["simp_grid"] = out
    return "\n".join([r"\begin{table*}[t]", r"\centering",
                      r"\caption{Calibration grid of the two CLAHE-free pipelines on BraTS~2021: mean Dice on calibration / test patients. Bold: the cell frozen on the calibration patients only (Section~\ref{sec:confirm}). The test values are shown for completeness and were not used; on the test patients the best cells would have been " + f"$({int(out['MCD-noCLAHE']['test_best'][2:4])},{int(out['MCD-noCLAHE']['test_best'][4])})$ and $({int(out['SMCD']['test_best'][2:4])},{int(out['SMCD']['test_best'][4])})$." + "}",
                      r"\label{tab:simpgrid}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
                      r"\begin{tabular}{l" + "c" * len(ros) + "}", r"\toprule",
                      " & " + " & ".join(f"$r_o={ro}$" for ro in ros) + r" \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]) + "\n"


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
            p, rng, "Component ablations at the calibrated operating point. $\\Delta$Dice: variant minus calibrated MCD on the test patients, paired, with bootstrap 95\\% CI. Net better: share of all 988 test patients improved minus share worsened (ties count as zero), the full-cohort paired effect, with bootstrap 95\\% CI. $n$: patients whose Dice changed; $r_{rb}$ and the paired Wilcoxon $p$ are computed on them only (the Wilcoxon test discards zero differences), so $r_{rb}$ describes the changed subset, not the cohort. Holm family: the eight comparisons with the calibrated MCD in this table. Cal.\\ Dice: mean on the calibration patients. Time: mean wall-clock seconds per slice in this run (parallel workers on the machine in Section~\\ref{sec:setup}); indicative only.",
            "tab:ablate8", R, "ablate8"))
    p = os.path.join(a.results, "brats_sens8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_sens8.tex"), "w").write(compare(
            p, rng, "Sensitivity of the calibrated MCD to its fixed parameters (one parameter changed at a time). Columns as in Table~\\ref{tab:ablate8}; Holm family: the thirteen comparisons with the calibrated MCD in this table.",
            "tab:sens8", R, "sens8", show_time=False))
    p = os.path.join(a.results, "brats_cal8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        detection(p, rng, R)
    p = os.path.join(a.results, "brats_iters8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_iters.tex"), "w").write(iters_table(p, rng, R))
    p = os.path.join(a.results, "brats_rg8")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_rg8.tex"), "w").write(rg_table(p, rng, R))
    p = os.path.join(a.results, "brats_ncgrid")
    if os.path.exists(os.path.join(p, "per_slice.csv")):
        open(os.path.join(a.tables, "tab_ncgrid.tex"), "w").write(ncgrid_table(p, rng, R))
    p = os.path.join(a.results, "brats_simp")
    fzp = os.path.join(a.results, "frozen_configs.json")
    if os.path.exists(os.path.join(p, "per_slice.csv")) and os.path.exists(fzp):
        open(os.path.join(a.tables, "tab_simpgrid.tex"), "w").write(simp_grid_table(p, fzp, R))
    t = clahe_tertiles(a.results, rng, R)
    if t:
        open(os.path.join(a.tables, "tab_clahe_tert.tex"), "w").write(t)
    t = resolution_table(a.results, rng, R)
    if t:
        open(os.path.join(a.tables, "tab_res.tex"), "w").write(t)
    shape_analysis(a.results, R)
    json.dump(R, open(os.path.join(a.tables, "review3.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
