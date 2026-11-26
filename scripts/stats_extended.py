#!/usr/bin/env python3
"""Patient-level statistics requested in review, computed from per_slice.csv.

* patient-level cluster-bootstrap 95% CIs for mean Dice / HD95
* patient-level paired Wilcoxon tests (slices averaged per patient first)
* Holm-corrected ablation tests (slice- and patient-level)
* Spearman rho between r* and GT equivalent radius with bootstrap CI
* effect of MGAC refinement on correctly localised seeds
* BraTS false-negative analysis by tumour-size tertile
* bootstrap CI of the detection AUC on test patients

python scripts/stats_extended.py --figshare results/figshare --brats results/brats --tables out/tables
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

B = 2000
SEED = 0
MAIN = ["Otsu+Morph", "K-means", "FCM", "Chan-Vese", "Watershed", "RegionGrow", "AMCD"]
ABL = ["A1-fixedSE", "A2-noRecon", "A3-noRefine", "A4-singleGrad", "A5-noAsym"]


def holm(pv):
    keys = [k for k in pv if not np.isnan(pv[k])]
    order = sorted(keys, key=pv.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        out[k] = run
    return out


def cluster_boot(df, col, rng, b=B):
    """Mean of `col` with a patient-level (cluster) bootstrap CI."""
    g = df.groupby("patient")[col]
    sums, cnts = g.sum().values, g.count().values
    n = len(sums)
    stats = np.empty(b)
    for i in range(b):
        k = rng.integers(0, n, n)
        stats[i] = sums[k].sum() / max(cnts[k].sum(), 1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired(df, a, b, col="dice", level="slice"):
    x = df[df.method == a].set_index("id")
    y = df[df.method == b].set_index("id")
    j = x.index.intersection(y.index)
    if level == "patient":
        xa = x.loc[j].groupby("patient")[col].mean()
        ya = y.loc[j].groupby("patient")[col].mean()
        xa, ya = xa.align(ya, join="inner")
    else:
        xa, ya = x.loc[j, col], y.loc[j, col]
    d = (xa - ya).dropna()
    if (d != 0).sum() < 5:
        return float(d.mean()), np.nan, len(d)
    return float(d.mean()), float(wilcoxon(d[d != 0]).pvalue), len(d)


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}"


def table(lines_body, caption, label, cols, head, star=False):
    env = "table*" if star else "table"
    return "\n".join([f"\\begin{{{env}}}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                      r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%" if star else "",
                      f"\\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule", *lines_body,
                      r"\bottomrule", r"\end{tabular}" + ("}" if star else ""), f"\\end{{{env}}}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figshare", required=True)
    ap.add_argument("--brats", required=True)
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(__file__), "..", "out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    rng = np.random.default_rng(SEED)
    F = pd.read_csv(os.path.join(a.figshare, "per_slice.csv"))
    Bt = pd.read_csv(os.path.join(a.brats, "per_slice.csv"))
    Fp, Bp = F[F.has_tumour == 1], Bt[Bt.has_tumour == 1]
    R = {}

    # 1. CIs and patient-level tests for the main comparison
    body = []
    for m in MAIN:
        row = [r"\textbf{AMCD}" if m == "AMCD" else m]
        for name, D in (("figshare", Fp), ("brats", Bp)):
            g = D[D.method == m]
            mu, lo, hi = cluster_boot(g, "dice", rng)
            R[f"{name}_{m}_dice_ci"] = (mu, lo, hi)
            row.append(f"{mu:.3f} [{lo:.3f}, {hi:.3f}]")
            if m != "AMCD":
                _, p, n = paired(D, "AMCD", m, level="patient")
                R[f"{name}_{m}_p_patient"] = p
                row.append(None)
            else:
                row.append("--")
        body.append(row)
    for name, D in (("figshare", Fp), ("brats", Bp)):
        adj = holm({m: R[f"{name}_{m}_p_patient"] for m in MAIN[:-1]})
        for r_ in body:
            m = "AMCD" if r_[0].startswith(r"\textbf") else r_[0]
            if m != "AMCD":
                idx = 2 if name == "figshare" else 4
                r_[idx] = fmt_p(adj.get(m))
                R[f"{name}_{m}_p_patient_holm"] = adj.get(m)
    lines = [" & ".join(r_) + r" \\" for r_ in body]
    nF, nB = Fp.patient.nunique(), Bp.patient.nunique()
    open(os.path.join(a.tables, "tab_ci.tex"), "w").write(table(
        lines, f"Mean Dice with patient-level cluster-bootstrap 95\\% CIs ({B} resamples) and Holm-corrected patient-level Wilcoxon $p$-values against AMCD (slices averaged per patient first; Figshare: {nF} patients, BraTS: {nB} patients).",
        "tab:ci", "lcccc", r"Method & Figshare Dice [95\% CI] & $p$ (patient) & BraTS Dice [95\% CI] & $p$ (patient) \\", star=True))

    # 2. ablations, Holm-corrected
    body = []
    ps_s = {m: paired(Fp, "AMCD", m)[1] for m in ABL}
    ps_p = {m: paired(Fp, "AMCD", m, level="patient")[1] for m in ABL}
    hs, hp = holm(ps_s), holm(ps_p)
    for m in ABL:
        d, _, n = paired(Fp, "AMCD", m)
        mu = Fp[Fp.method == m].dice.mean()
        body.append(f"{m} & {mu:.3f} & {-d:+.3f} & {fmt_p(hs.get(m))} & {fmt_p(hp.get(m))} \\\\")
        R[f"abl_{m}"] = dict(dice=mu, delta=-d, p_slice_holm=hs.get(m), p_patient_holm=hp.get(m))
    open(os.path.join(a.tables, "tab_ablation_stats.tex"), "w").write(table(
        body, "Ablations on Figshare: change in mean Dice relative to full AMCD (0.210) and Holm-corrected paired Wilcoxon $p$-values at slice and patient level.",
        "tab:ablation_stats", "lcccc", r"Variant & Dice & $\Delta$Dice & $p$ (slice, Holm) & $p$ (patient, Holm) \\"))

    # 3. r* vs size
    for name, D in (("figshare", Fp), ("brats", Bp)):
        g = D[D.method == "AMCD"].dropna(subset=["r_star"])
        req = np.sqrt(g.gt_area / np.pi).values
        rs = g.r_star.values
        rho = spearmanr(rs, req).correlation
        pats = g.patient.values
        up = np.unique(pats)
        idx = {p: np.where(pats == p)[0] for p in up}
        bs = []
        for _ in range(B):
            k = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
            bs.append(spearmanr(rs[k], req[k]).correlation)
        R[f"{name}_rho"] = (float(rho), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))

    # 4. MGAC on correctly localised seeds (seed = A3 output overlaps GT)
    s3 = Fp[Fp.method == "A3-noRefine"].set_index("id")
    full = Fp[Fp.method == "AMCD"].set_index("id")
    loc_ids = s3.index[s3.dice > 0]
    body = []
    for col in ("dice", "hd95", "assd"):
        x, y = full.loc[loc_ids, col], s3.loc[loc_ids, col]
        d = (x - y).dropna()
        p = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() >= 5 else np.nan
        R[f"mgac_loc_{col}"] = dict(seed=float(y.mean()), refined=float(x.mean()), delta=float(d.mean()), p=p, n=int(len(d)))
        body.append(f"{col.upper() if col != 'dice' else 'Dice'} & {y.mean():.3f} & {x.mean():.3f} & {d.mean():+.3f} & {fmt_p(p)} \\\\")
    # same on BraTS is not possible (no A3 run there); report Figshare only
    open(os.path.join(a.tables, "tab_mgac_localised.tex"), "w").write(table(
        body, f"Effect of MGAC refinement on the {len(loc_ids)} Figshare slices whose seed overlaps the tumour (seed = A3 output; paired Wilcoxon, uncorrected). HD95/ASSD in pixels.",
        "tab:mgac_loc", "lcccc", r"Metric & Seed only & After MGAC & $\Delta$ & $p$ \\"))

    # 5. BraTS false-negative analysis by size tertile
    g = Bp[Bp.method == "AMCD"].copy()
    g["size_t"] = pd.qcut(g.gt_area, 3, labels=["small", "medium", "large"])
    body = []
    for t, h in g.groupby("size_t", observed=True):
        miss = (h.dice < 0.1).mean()
        under = ((h.sensitivity < 0.5) & (h.precision >= 0.8)).mean()
        body.append(f"{t.capitalize()} ({int(h.gt_area.min())}--{int(h.gt_area.max())}) & {len(h)} & {h.dice.mean():.3f} & {h.sensitivity.mean():.3f} & {h.precision.mean():.3f} & {100*under:.1f} & {100*miss:.1f} \\\\")
        R[f"brats_size_{t}"] = dict(n=len(h), dice=h.dice.mean(), sens=h.sensitivity.mean(), prec=h.precision.mean(), under=under, miss=miss)
    tot_under = ((g.sensitivity < 0.5) & (g.precision >= 0.8)).mean()
    tot_miss = (g.dice < 0.1).mean()
    R["brats_under_all"], R["brats_miss_all"] = tot_under, tot_miss
    body.append(r"\midrule")
    body.append(f"All & {len(g)} & {g.dice.mean():.3f} & {g.sensitivity.mean():.3f} & {g.precision.mean():.3f} & {100*tot_under:.1f} & {100*tot_miss:.1f} \\\\")
    open(os.path.join(a.tables, "tab_brats_fn.tex"), "w").write(table(
        body, "AMCD error analysis on BraTS FLAIR by whole-tumour area tertile (mm$^2$). Under-segmented: sensitivity $<0.5$ with precision $\\ge0.8$ (lesion found, margin missed). Missed: Dice $<0.1$ (wrong or no region).",
        "tab:brats_fn", "lcccccc", r"Size tertile (mm$^2$) & $n$ & Dice & Sens. & Prec. & Under-seg. (\%) & Missed (\%) \\"))

    # 6. AUC CI on test patients
    d = Bt[Bt.method == "AMCD"]
    h = d.patient.apply(lambda p: int(hashlib.md5(str(p).encode()).hexdigest(), 16) % 100)
    t = d[h >= 20]
    up = t.patient.unique()
    grp = {p: v for p, v in t.groupby("patient")}
    bs = []
    for _ in range(B):
        s = pd.concat([grp[p] for p in rng.choice(up, len(up))])
        if s.has_tumour.nunique() == 2:
            bs.append(roc_auc_score(s.has_tumour, s.score))
    R["auc_test"] = (float(roc_auc_score(t.has_tumour, t.score)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

    # 7. patients / slices in the Figshare sample
    R["figshare_patients"] = int(nF)
    R["figshare_slices_per_patient_max"] = int(Fp[Fp.method == "AMCD"].groupby("patient").size().max())

    with open(os.path.join(a.tables, "stats_extended.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o)
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
