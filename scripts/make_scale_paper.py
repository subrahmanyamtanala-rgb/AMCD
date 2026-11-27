#!/usr/bin/env python3
"""All tables, figures and numbers for the scale-study manuscript.

Inputs (per_slice.csv in each folder):
  results/brats        main run: v1 AMCD (with asymmetry) + six baselines, tumour + tumour-free slices
  results/brats_grid   --suite fixedgrid: G<ro><rc> for r_o in {1,2,3,4,6}, r_c in {1,2,3}; v1-noAsym; v2
  results/brats_rev2   --suite revision2: R06..R20 (r_c=1); Oracle-quarter/half/derive
  results/figshare_grid, results/figshare/brainmask_check/brainmask_check.csv  (limitation section)

Protocol: patients are split 20/80 by an MD5 hash of the patient id (same split as the
detection study). The fixed radius is selected by mean Dice on the calibration patients
only; every comparison is reported on the test patients.

python scripts/make_scale_paper.py --out-tables ../manuscript/tables --out-figures ../manuscript/figures
"""
import argparse
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

B, SEED = 2000, 0
BASE = ["Otsu+Morph", "K-means", "FCM", "Chan-Vese", "Watershed", "RegionGrow"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})


def hsplit(df):
    h = df.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100)
    return h < 20


def _seed(x):
    """Seed derived from the data, so the same per-patient values always give the same
    bootstrap CI, whichever table or sentence reports them."""
    return int(hashlib.md5(np.round(np.asarray(x, float), 10).tobytes()).hexdigest()[:8], 16)


def ci(x, rng=None):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    r = np.random.default_rng(_seed(x))
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rbc_ci(d):
    from scipy.stats import rankdata
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]

    def f(v):
        v = v[v != 0]
        rk = rankdata(np.abs(v))
        return (rk[v > 0].sum() - rk[v < 0].sum()) / rk.sum() if len(v) else 0.0
    r = np.random.default_rng(_seed(d))
    bs = [f(d[r.integers(0, len(d), len(d))]) for _ in range(B)]
    return float(f(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(pv):
    out, run = {}, 0.0
    ks = sorted([k for k in pv if not np.isnan(pv[k])], key=pv.get)
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * pv[k]))
        out[k] = run
    return out


def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 1e-3:
        m_, e_ = f"{p:.1e}".split("e")
        return f"${m_}\\times10^{{{int(e_)}}}$"
    return f"{p:.3f}"


def tex_table(cap, lab, cols, head, body, star=False, resize=False):
    env = "table*" if star else "table"
    L = [f"\\begin{{{env}}}[t]", r"\centering", f"\\caption{{{cap}}}", f"\\label{{{lab}}}", r"\footnotesize",
         r"\setlength{\tabcolsep}{3pt}"]
    if resize:
        L.append(r"\resizebox{\linewidth}{!}{%")
    L += [f"\\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule", *body, r"\bottomrule",
          r"\end{tabular}" + ("}" if resize else ""), f"\\end{{{env}}}"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--out-tables", required=True)
    ap.add_argument("--out-figures", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_tables, exist_ok=True)
    os.makedirs(a.out_figures, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rd = lambda p: pd.read_csv(os.path.join(a.results, p, "per_slice.csv"))
    main_ = rd("brats")
    grid, rev2 = rd("brats_grid"), rd("brats_rev2")
    # R06 duplicates G61 bit-for-bit; R08..R20 are r_c=1 extensions
    fixed = pd.concat([grid[grid.method.str.match(r"^G\d\d$")],
                       rev2[rev2.method.str.match(r"^R\d\d$") & (rev2.method != "R06")]])
    fixed = fixed.assign(ro=lambda d: np.where(d.method.str.startswith("G"), d.method.str[1:-1], d.method.str[1:]).astype(int),
                         rc=lambda d: np.where(d.method.str.startswith("G"), d.method.str[-1], "1").astype(int))
    fixed["cfg"] = "F(" + fixed.ro.astype(str) + "," + fixed.rc.astype(str) + ")"
    pos = lambda d: d[d.has_tumour == 1]
    fixed = pos(fixed)
    is_cal = hsplit(fixed)
    calm = fixed[is_cal].groupby("cfg").dice.mean()
    best = calm.idxmax()
    R = dict(best=best, cal_grid=calm.round(4).to_dict(),
             test_grid=fixed[~is_cal].groupby("cfg").dice.mean().round(4).to_dict(),
             n_cal_pat=int(fixed[is_cal].patient.nunique()), n_test_pat=int(fixed[~is_cal].patient.nunique()))

    # ---- assemble all methods on test patients ----
    def take(df, m, name):
        x = pos(df[df.method == m]).copy()
        x["name"] = name
        return x
    parts = [fixed[fixed.cfg == best].assign(name="CAL")]
    for m in BASE:
        parts.append(take(main_, m, m))
    parts += [take(main_, "AMCD", "v1"), take(grid, "v1-noAsym", "v1-noAsym"), take(grid, "v2", "v2"),
              take(rev2, "Oracle-quarter", "OR25"), take(rev2, "Oracle-derive", "ORD"), take(rev2, "Oracle-half", "OR50")]
    allm = pd.concat(parts)
    test = allm[~hsplit(allm)]
    R["n_test_slices"] = int(test[test.name == "CAL"].id.nunique())
    piv = test.pivot(index="id", columns="name", values="dice")

    # ---- per-patient grid optimum (upper bound within the tested grid) ----
    tfix = fixed[~is_cal].reset_index(drop=True)
    gpiv = tfix.pivot(index="id", columns="cfg", values="dice")
    gopt = gpiv.max(axis=1)
    gcfg = gpiv.idxmax(axis=1)
    opt_rows = tfix.loc[tfix.groupby("id").dice.idxmax()].set_index("id")
    req_t = np.sqrt(opt_rows.gt_area / np.pi)
    piv["GRIDOPT"] = gopt.reindex(piv.index)
    gap = (gopt - gpiv[best]).dropna()
    R["gridopt"] = dict(dice=float(gopt.mean()), median=float(gopt.median()), n_cells=int(gpiv.shape[1]),
                        gap_mean=float(gap.mean()), gap_median=float(gap.median()), gap_gt01=float((gap > 0.1).mean()),
                        ro_med=float(opt_rows.ro.median()), ro_q1=float(opt_rows.ro.quantile(.25)), ro_q3=float(opt_rows.ro.quantile(.75)),
                        rho_ro_req=float(spearmanr(opt_rows.ro, req_t).correlation),
                        ratio_med=float((opt_rows.ro / req_t).median()), ratio_q1=float((opt_rows.ro / req_t).quantile(.25)),
                        ratio_q3=float((opt_rows.ro / req_t).quantile(.75)),
                        top_cfgs=gcfg.value_counts().head(5).to_dict())
    mu, lo, hi = ci(gopt, rng)
    R["gridopt"].update(lo=lo, hi=hi)

    def rank_biserial(dd):
        dd = dd[dd != 0]
        from scipy.stats import rankdata
        rk = rankdata(np.abs(dd))
        return float((rk[dd > 0].sum() - rk[dd < 0].sum()) / rk.sum())

    # ---- Table: main comparison on test patients ----
    order = BASE + ["v1", "v1-noAsym", "v2", "CAL"]
    lab = {"v1": "Global spectrum $r^\\star$ (v1, with asymmetry)", "v1-noAsym": "Global spectrum $r^\\star$ (v1)",
           "v2": "Candidate granulometry (v2)", "CAL": f"\\textbf{{Calibrated MCD}} $(r_o,r_c)={best[1:]}$",
           "RegionGrow": "Region growing", "Otsu+Morph": "Otsu + morphology", "K-means": "$k$-means",
           "FCM": "Fuzzy $c$-means", "Chan-Vese": "Chan--Vese", "Watershed": "Watershed",
           "OR25": "Size rule $r_o=\\mathrm{round}(R_{eq}/4)$", "ORD": "Size rule: $R_{eq}$ in Eq.~(\\ref{eq:radii})",
           "OR50": "Size rule $r_o=\\mathrm{round}(R_{eq}/2)$"}
    pv = {}
    for m in order[:-1]:
        d = (piv["CAL"] - piv[m]).dropna()
        pv[m] = wilcoxon(d[d != 0]).pvalue
    adj = holm(pv)
    body = []
    for m in order:
        g = test[test.name == m]
        mu, lo, hi = ci(g.dice, rng)
        dd = (piv["CAL"] - piv[m]).dropna() if m != "CAL" else pd.Series(dtype=float)
        if m != "CAL":
            dmu, dlo, dhi = ci(dd, rng)
            rb, rblo, rbhi = rbc_ci(dd.values)
            R[f"diff_{m}"] = dict(mean=dmu, lo=dlo, hi=dhi, rbc=rb, rbc_lo=rblo, rbc_hi=rbhi, n=int(len(dd)),
                                  win=float((dd > 0).mean()), loss=float((dd < 0).mean()))
        R[f"dist_{m}"] = {c: dict(median=float(g[c].median()), q1=float(g[c].quantile(.25)), q3=float(g[c].quantile(.75)),
                                  n=int(g[c].notna().sum())) for c in ("dice", "sensitivity", "precision", "hd95", "assd")}
        R[f"test_{m}"] = dict(dice=mu, lo=lo, hi=hi, median=float(g.dice.median()), jac=float(g.jaccard.mean()),
                              sens=float(g.sensitivity.mean()), prec=float(g.precision.mean()),
                              hd95=float(g.hd95.mean()), assd=float(g.assd.mean()), p_holm=adj.get(m),
                              delta=float((piv["CAL"] - piv[m]).mean()) if m != "CAL" else 0.0)
        if m == "CAL":
            body.append(r"\midrule")
        body.append(f"{lab[m]} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {g.dice.median():.3f} & {g.sensitivity.mean():.3f} & "
                    f"{g.precision.mean():.3f} & {g.hd95.mean():.1f} & {g.assd.mean():.1f} & {fp(adj.get(m))} \\\\")
    open(os.path.join(a.out_tables, "tab_main.tex"), "w").write(tex_table(
        f"Whole-tumour segmentation on the {R['n_test_slices']} BraTS 2021 FLAIR test patients (one slice each). Mean Dice with bootstrap 95\\% CI; HD95 and ASSD in mm. $p$: Holm-corrected paired Wilcoxon test of the calibrated MCD against each method. The calibrated radius was selected on the {R['n_cal_pat']} calibration patients only.",
        "tab:main", "lccccccc",
        r"Method & Dice [95\% CI] & Median & Sens. & Prec. & HD95 & ASSD & $p$ \\", body, star=True, resize=True))

    # ---- Table: distributions (median [IQR], n) and paired differences ----
    body = []
    for m in order:
        D = R[f"dist_{m}"]
        cells = [f"{D[c]['median']:.3f} [{D[c]['q1']:.3f}, {D[c]['q3']:.3f}]" if c in ("dice", "sensitivity", "precision")
                 else f"{D[c]['median']:.1f} [{D[c]['q1']:.1f}, {D[c]['q3']:.1f}]" for c in ("dice", "sensitivity", "precision", "hd95", "assd")]
        if m == "CAL":
            body.append(r"\midrule")
        body.append(f"{lab[m]} & " + " & ".join(cells) + f" & {D['hd95']['n']} \\\\")
    open(os.path.join(a.out_tables, "tab_dist.tex"), "w").write(tex_table(
        "Per-patient distributions on the test patients: median [interquartile range]. HD95 and ASSD in mm; $n_b$: number of non-empty predictions over which boundary metrics are computed (Dice, sensitivity and precision use all 988 patients).",
        "tab:dist", "lcccccc", r"Method & Dice & Sens. & Prec. & HD95 & ASSD & $n_b$ \\", body, star=True, resize=True))
    body = []
    for m in order[:-1]:
        D = R[f"diff_{m}"]
        body.append(f"{lab[m]} & {D['mean']:+.3f} [{D['lo']:+.3f}, {D['hi']:+.3f}] & {D['rbc']:+.2f} [{D['rbc_lo']:+.2f}, {D['rbc_hi']:+.2f}] & "
                    f"{100 * D['win']:.0f} / {100 * D['loss']:.0f} & {fp(R[f'test_{m}']['p_holm'])} \\\\")
    open(os.path.join(a.out_tables, "tab_diff.tex"), "w").write(tex_table(
        "Paired Dice differences, calibrated MCD minus each method, on the 988 test patients: mean with bootstrap 95\\% CI, matched-pairs rank-biserial correlation $r_{rb}$ (effect size, $-1$ to $1$) with bootstrap 95\\% CI, share of patients where the calibrated MCD is better / worse (\\%), and Holm-corrected Wilcoxon $p$.",
        "tab:diff", r">{\raggedright\arraybackslash}p{3.6cm}cccc", r"Comparison & $\Delta$Dice [95\% CI] & $r_{rb}$ [95\% CI] & Better/worse (\%) & $p$ \\", body, resize=True))

    # ---- split manifest and cohort flow ----
    mm = main_[main_.method == "AMCD"][["id", "patient", "has_tumour"]].copy()
    mm["split"] = np.where(hsplit(mm), "calibration", "test")
    mm.to_csv(os.path.join(a.out_tables, "split_manifest.csv"), index=False)
    R["flow"] = dict(patients=int(mm.patient.nunique()), pos=int((mm.has_tumour == 1).sum()), neg=int((mm.has_tumour == 0).sum()),
                     no_neg=int(mm.patient.nunique() - mm[mm.has_tumour == 0].patient.nunique()),
                     cal_pos=int(((mm.split == "calibration") & (mm.has_tumour == 1)).sum()),
                     cal_neg=int(((mm.split == "calibration") & (mm.has_tumour == 0)).sum()),
                     test_pos=int(((mm.split == "test") & (mm.has_tumour == 1)).sum()),
                     test_neg=int(((mm.split == "test") & (mm.has_tumour == 0)).sum()))

    # ---- grid optimum: which radius each patient selects (ties counted) ----
    ties = gpiv.ge(gopt.values[:, None] - 1e-12).sum(axis=1)
    R["gridopt"]["n_ties"] = int((ties > 1).sum())
    R["gridopt"]["near002_median"] = float(gpiv.ge(gopt.values[:, None] - 0.02).sum(axis=1).median())
    cnt = gcfg.value_counts()
    R["gridopt"]["counts"] = {k: int(v) for k, v in cnt.items()}
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    order_c = sorted(gpiv.columns, key=lambda c: (int(c[2:-1].split(",")[0]), int(c[-2])))
    ax.bar(range(len(order_c)), [cnt.get(c, 0) for c in order_c],
           color=["#2a6f97" if c == best else "#9db4c0" for c in order_c])
    ax.set_xticks(range(len(order_c)), [c[1:] for c in order_c], rotation=60, fontsize=6)
    ax.set_ylabel("patients")
    ax.set_xlabel("$(r_o, r_c)$ giving the patient's highest Dice (ties: first in grid order)")
    ax.set_title(f"Per-patient best cell on the {len(gopt)} test patients (dark: calibrated cell)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_figures, "fig_gridopt_counts.pdf"))
    plt.close(fig)

    # ---- S5: label-free two-level rule, every choice made on calibration patients ----
    allfix = fixed.copy()
    allfix["pred_area"] = (allfix.sensitivity * allfix.gt_area / allfix.precision).replace([np.inf, -np.inf], np.nan)
    pv_all = allfix.pivot(index="id", columns="cfg", values="dice")
    pa_all = allfix.pivot(index="id", columns="cfg", values="pred_area")
    calid = set(allfix[is_cal].id)
    cal_ids = [i for i in pv_all.index if i in calid]
    test_ids = [i for i in pv_all.index if i not in calid]
    probes = [c for c in ("F(2,1)", "F(4,1)", "F(6,1)") if c in pv_all]
    smalls = [c for c in ("F(2,1)", "F(3,1)", "F(4,1)", "F(6,1)") if c in pv_all]
    bestsel = None
    for pr in probes:
        for sm in smalls:
            for q in np.round(np.arange(0.05, 0.65, 0.05), 2):
                A = pa_all.loc[cal_ids, pr].quantile(q)
                use_small = pa_all.loc[cal_ids, pr] < A
                v = np.where(use_small, pv_all.loc[cal_ids, sm], pv_all.loc[cal_ids, best]).mean()
                if bestsel is None or v > bestsel[0]:
                    bestsel = (float(v), pr, sm, float(q), float(A))
    _, pr, sm, q, A = bestsel
    use_small_t = pa_all.loc[test_ids, pr] < A
    two = pd.Series(np.where(use_small_t, pv_all.loc[test_ids, sm], pv_all.loc[test_ids, best]), index=test_ids)
    piv["TWO"] = two.reindex(piv.index)
    d2 = (piv["TWO"] - piv["CAL"]).dropna()
    mu, lo, hi = ci(two)
    dm, dl, dh = ci(d2)
    R["two_level"] = dict(probe=pr, small=sm, q=q, area_thr=A, cal_dice=bestsel[0], dice=mu, lo=lo, hi=hi,
                          delta=dm, dlo=dl, dhi=dh, p=float(wilcoxon(d2[d2 != 0]).pvalue),
                          switched=float(use_small_t.mean()), n=int(len(two)))
    # S5 failure modes by size tertile (tertile edges as in the subgroup table: test-patient areas)
    ga = allfix.drop_duplicates("id").set_index("id").gt_area.reindex(test_ids)
    e5 = np.quantile(ga, [0, 1 / 3, 2 / 3, 1])
    t5 = pd.cut(ga, e5, labels=["Small", "Medium", "Large"], include_lowest=True)
    gain = pv_all.loc[test_ids, sm] - pv_all.loc[test_ids, best]  # small radius minus calibrated, per patient
    fm = {}
    for tt in ["Small", "Medium", "Large"]:
        ids = t5[t5 == tt].index
        sw = use_small_t.loc[ids]
        g = gain.loc[ids]
        fm[tt] = dict(n=int(len(ids)), switched=float(sw.mean()),
                      switched_and_worse=float(((g < 0) & sw).sum() / max(sw.sum(), 1)),
                      switched_and_better=float(((g > 0) & sw).sum() / max(sw.sum(), 1)),
                      not_switched_but_small_better=float(((g > 0) & ~sw).sum() / max((~sw).sum(), 1)),
                      mean_change=float(np.where(sw, g, 0).mean()),
                      probe_dice_when_switched=float(pv_all.loc[ids, pr][sw].median()) if sw.any() else np.nan,
                      probe_area_ratio_when_switched=float((pa_all.loc[ids, pr][sw] / ga.loc[ids][sw]).median()) if sw.any() else np.nan)
    R["two_level_failure"] = fm

    # ---- subgroup statistics by size tertile ----
    edges_t = np.quantile(test[test.name == "CAL"].gt_area, [0, 1 / 3, 2 / 3, 1])
    area_t = test[test.name == "CAL"].set_index("id").gt_area
    tert = pd.cut(area_t, edges_t, labels=["Small", "Medium", "Large"], include_lowest=True)
    R["tertile_edges"] = [float(e) for e in edges_t]
    body = []
    for tt in ["Small", "Medium", "Large"]:
        ids = tert[tert == tt].index
        first = True
        for m in ["RegionGrow", "v1-noAsym", "OR25", "TWO"]:
            dd = (piv.loc[ids, m] - piv.loc[ids, "CAL"]).dropna()
            dm_, dl_, dh_ = ci(dd)
            rb, rbl, rbh = rbc_ci(dd.values)
            p_ = float(wilcoxon(dd[dd != 0]).pvalue)
            mu_c, lo_c, hi_c = ci(piv.loc[ids, "CAL"])
            mu_m, lo_m, hi_m = ci(piv.loc[ids, m])
            R[f"sub_{tt}_{m}"] = dict(n=int(len(dd)), cal=mu_c, cal_lo=lo_c, cal_hi=hi_c, m=mu_m, m_lo=lo_m, m_hi=hi_m,
                                      delta=dm_, dlo=dl_, dhi=dh_, rbc=rb, p=p_)
            name_m = {"RegionGrow": "Region growing", "v1-noAsym": "Global $r^\\star$ (v1)",
                      "OR25": "Size rule $R_{eq}/4$ (oracle)", "TWO": "Two-level rule (S5)"}[m]
            cal_txt = f"{mu_c:.3f} [{lo_c:.3f}, {hi_c:.3f}]" if first else ""
            body.append(f"{tt + f' ($n$={len(dd)})' if first else ''} & {cal_txt} & {name_m} & {mu_m:.3f} [{lo_m:.3f}, {hi_m:.3f}] & "
                        f"{dm_:+.3f} [{dl_:+.3f}, {dh_:+.3f}] & {rb:+.2f} & {fp(p_)} \\\\")
            first = False
        body.append(r"\midrule")
    open(os.path.join(a.out_tables, "tab_size_stats.tex"), "w").write(tex_table(
        f"Paired comparisons within tumour-area tertiles on the test patients (tertile boundaries {edges_t[1]:.0f} and {edges_t[2]:.0f}~mm$^2$). Dice with bootstrap 95\\% CI; $\\Delta$: method minus calibrated MCD, paired; $r_{{rb}}$: rank-biserial effect size; $p$: uncorrected paired Wilcoxon (exploratory subgroup analysis).",
        "tab:size_stats", "lllcccc",
        r"Tertile & Calibrated MCD & Comparator & Comparator Dice & $\Delta$Dice [95\% CI] & $r_{rb}$ & $p$ \\",
        body[:-1], star=True, resize=True))

    # ---- Figure: per-patient distributions ----
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    show = ["RegionGrow", "v1-noAsym", "v2", "CAL", "OR25", "GRIDOPT"]
    data = [piv[m].dropna().values for m in show]
    names = ["Region\ngrowing", "Global $r^\\star$\n(v1)", "Candidate\n(v2)", "Calibrated\n(8,1)", "Size rule\n$R_{eq}/4$", "Per-patient\noptimum"]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for k, b_ in enumerate(vp["bodies"]):
        b_.set_facecolor("#2a6f97" if show[k] == "CAL" else ("#bbbbbb" if show[k] in ("OR25", "GRIDOPT") else "#d9d9d9"))
        b_.set_alpha(0.8)
    ax.set_xticks(range(1, len(show) + 1), names, fontsize=7)
    ax.set_ylabel("per-patient Dice")
    ax.axvline(4.5, color="k", lw=0.5, ls=":")
    ax.text(5.5, 0.02, "ground-truth-informed", ha="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_figures, "fig_distributions.pdf"))
    plt.close(fig)

    # ---- Table: oracle ----
    body = [f"Per-patient optimum over the {gpiv.shape[1]} fixed cells (upper bound) & "
            f"{int(R['gridopt']['ro_med'])} ({int(R['gridopt']['ro_q1'])}--{int(R['gridopt']['ro_q3'])}) & "
            f"{R['gridopt']['dice']:.3f} [{R['gridopt']['lo']:.3f}, {R['gridopt']['hi']:.3f}] & {R['gridopt']['gap_mean']:+.3f} & -- \\\\", r"\midrule"]
    for m in ["CAL", "OR25", "ORD", "OR50"]:
        g = test[test.name == m]
        mu, lo, hi = ci(g.dice, rng)
        d = (piv[m] - piv["CAL"]).dropna()
        p = np.nan if m == "CAL" else wilcoxon(d[d != 0]).pvalue
        R[f"oracle_{m}"] = dict(dice=mu, lo=lo, hi=hi, delta=float(d.mean()), p=p,
                                ro_med=float(g.r_o.median()), ro_q1=float(g.r_o.quantile(.25)), ro_q3=float(g.r_o.quantile(.75)))
        rr = f"{int(g.r_o.median())} ({int(g.r_o.quantile(.25))}--{int(g.r_o.quantile(.75))})"
        body.append(f"{lab[m]} & {rr} & {mu:.3f} [{lo:.3f}, {hi:.3f}] & {d.mean():+.3f} & {fp(p)} \\\\")
    open(os.path.join(a.out_tables, "tab_oracle.tex"), "w").write(tex_table(
        "Ground-truth-informed scale selection on the test patients (exploratory; not a method). Top row: for each patient the best of all fixed $(r_o,r_c)$ cells, an upper bound within the tested grid. Other rows: size-based rules from the reference equivalent radius $R_{eq}=\\sqrt{|T|/\\pi}$. $r_o$: median (IQR) over slices. $\\Delta$ and $p$ (uncorrected paired Wilcoxon) are relative to the calibrated radius.",
        "tab:oracle", "lcccc", r"Scale rule & $r_o$ & Dice [95\% CI] & $\Delta$ & $p$ \\", body, resize=True))

    # ---- Table: size strata ----
    edges = np.quantile(test[test.name == "CAL"].gt_area, [0, 1 / 3, 2 / 3, 1])
    t = test.copy()
    t["tt"] = pd.cut(t.gt_area, edges, labels=["Small", "Medium", "Large"], include_lowest=True)
    body = []
    for tt, h in t.groupby("tt", observed=True):
        rng_ = f"{int(h.gt_area.min())}--{int(h.gt_area.max())}"
        first = True
        go = gopt.reindex(h[h.name == "CAL"].id)
        R[f"size_{tt}_GRIDOPT"] = dict(n=int(go.notna().sum()), dice=float(go.mean()))
        for m in ["RegionGrow", "v1-noAsym", "CAL", "OR25"]:
            g = h[h.name == m]
            R[f"size_{tt}_{m}"] = dict(n=len(g), dice=float(g.dice.mean()), sens=float(g.sensitivity.mean()),
                                       prec=float(g.precision.mean()), hd95=float(g.hd95.mean()))
            body.append(f"{tt + ' (' + rng_ + ')' if first else ''} & {lab[m]} & {len(g)} & {g.dice.mean():.3f} & "
                        f"{g.sensitivity.mean():.3f} & {g.precision.mean():.3f} & {g.hd95.mean():.1f} \\\\")
            first = False
        body.append(f" & Per-patient grid optimum (upper bound) & {int(go.notna().sum())} & {go.mean():.3f} & -- & -- & -- \\\\")
        body.append(r"\midrule")
    open(os.path.join(a.out_tables, "tab_size.tex"), "w").write(tex_table(
        "Test-patient results by whole-tumour area tertile (mm$^2$). HD95 in mm.", "tab:size", "llccccc",
        r"Tertile (area) & Method & $n$ & Dice & Sens. & Prec. & HD95 \\", body[:-1], star=True, resize=True))

    # ---- scale-estimate tracking ----
    for nm, df, col in (("v1", grid[grid.method == "v1-noAsym"], "r_star"), ("v2", grid[grid.method == "v2"], "r_cand")):
        df = pos(df).dropna(subset=[col])
        req = np.sqrt(df.gt_area / np.pi).values
        x = df[col].values
        bs = []
        for _ in range(B):
            k = rng.integers(0, len(x), len(x))
            bs.append(spearmanr(x[k], req[k]).correlation)
        R[f"rho_{nm}"] = (float(spearmanr(x, req).correlation), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        R[f"scale_mean_{nm}"] = float(x.mean())
        R[f"ro_mode_{nm}"] = int(df.r_o.mode().iloc[0])
        R[f"ro_mode_frac_{nm}"] = float((df.r_o == df.r_o.mode().iloc[0]).mean())
    R["req_mean"] = float(np.sqrt(pos(grid[grid.method == "v2"]).gt_area / np.pi).mean())
    R["req_median"] = float(np.sqrt(pos(grid[grid.method == "v2"]).gt_area / np.pi).median())

    # ---- Figure: scale sweep ----
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for rc, mk in ((1, "o"), (2, "s"), (3, "^")):
        for split_name, msk, ls in (("calibration", is_cal, "--"), ("test", ~is_cal, "-")):
            s = fixed[msk & (fixed.rc == rc)].groupby("ro").dice.mean()
            if len(s) > 1:
                ax[0].plot(s.index, s.values, ls=ls, marker=mk, ms=3, color=f"C{rc - 1}",
                           label=f"$r_c={rc}$, {split_name}" if split_name == "test" or rc == 1 else None)
    tb = fixed[(~is_cal) & (fixed.rc == 1)]
    bands = {ro: ci(tb[tb.ro == ro].dice, rng) for ro in sorted(tb.ro.unique())}
    xs = sorted(bands)
    ax[0].fill_between(xs, [bands[x][1] for x in xs], [bands[x][2] for x in xs], color="C0", alpha=0.18, lw=0,
                       label="95% CI, $r_c=1$ test")
    for m, c, ls_, lb in (("RegionGrow", "0.35", (0, (4, 2)), "Region growing (test)"),
                          ("v1-noAsym", "C3", (0, (1, 1.5)), "Global $r^\\star$, v1 (test)"),
                          ("OR25", "C4", (0, (6, 2, 1, 2)), "Size rule $R_{eq}/4$, oracle (test)")):
        ax[0].axhline(R[f"test_{m}"]["dice"] if m != "OR25" else R["oracle_OR25"]["dice"], color=c, lw=1.2, ls=ls_, label=lb)
    ax[0].set_xlabel("fixed opening radius $r_o$ (px)")
    ax[0].set_ylabel("mean Dice")
    ax[0].legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[0].set_title("(a) Scale sweep (dashed: calibration, solid: test)")
    s_sens = fixed[(~is_cal) & (fixed.rc == 1)].groupby("ro")[["sensitivity", "precision"]].mean()
    ax[1].plot(s_sens.index, s_sens.sensitivity, "o-", ms=3, label="sensitivity")
    ax[1].plot(s_sens.index, s_sens.precision, "s-", ms=3, label="precision")
    ax[1].set_xlabel("fixed opening radius $r_o$ (px), $r_c=1$")
    ax[1].set_title("(b) Sensitivity/precision trade-off (test)")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_figures, "fig_scale_sweep.pdf"))
    plt.close(fig)

    # ---- Figure: scale estimates vs tumour size ----
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, (nm, m, col) in enumerate((("Global $r^\\star$ (v1)", "v1-noAsym", "r_star"), ("Candidate (v2)", "v2", "r_cand"))):
        df = pos(grid[grid.method == m])
        req = np.sqrt(df.gt_area / np.pi)
        ax[k].scatter(req, df[col], s=3, alpha=0.35, color="C0", label=nm)
        xx = np.linspace(req.min(), req.max(), 10)
        ax[k].plot(xx, xx / 4, "k--", lw=0.8, label="$R_{eq}/4$ (best size rule)")
        r_ = R["rho_v1" if m == "v1-noAsym" else "rho_v2"]
        ax[k].set_title(f"({'ab'[k]}) {nm}: Spearman $\\rho$={r_[0]:.2f}", fontsize=8)
        ax[k].set_xlabel("reference equivalent radius $R_{eq}$ (px)")
        ax[k].set_ylabel("estimated scale (px)")
        ax[k].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_figures, "fig_scale_tracking.pdf"))
    plt.close(fig)

    # ---- Figshare limitation numbers ----
    fg = pd.read_csv(os.path.join(a.results, "figshare_grid", "per_slice.csv"))
    fgm = pos(fg).groupby("method").dice.mean()
    R["figshare_grid_range"] = (float(fgm.min()), float(fgm.max()))
    R["figshare_grid_n"] = int(fg.patient.nunique())
    bm = pd.read_csv(os.path.join(a.results, "figshare", "brainmask_check", "brainmask_check.csv"))
    R["figshare_bm"] = dict(n=len(bm), brain_frac_mean=float(bm.brain_frac_of_image.mean()),
                            gt_in_median=float(bm.gt_in_brain.median()))

    # ---- runtime (different runs; same machine) ----
    R["runtime"] = {"CAL": float(rev2[rev2.method == "R08"].runtime.mean()) if best == "F(8,1)" else
                    float(fixed[fixed.cfg == best].runtime.mean()),
                    **{m: float(main_[main_.method == m].runtime.mean()) for m in BASE + ["AMCD"]}}
    json.dump(R, open(os.path.join(a.out_tables, "scale_paper.json"), "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
