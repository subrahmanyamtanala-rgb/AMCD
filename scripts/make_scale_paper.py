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


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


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
    return r"$<10^{-4}$" if p < 1e-4 else f"{p:.3f}"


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

    # ---- Table: main comparison on test patients ----
    order = BASE + ["v1", "v1-noAsym", "v2", "CAL"]
    lab = {"v1": "Global spectrum $r^\\star$ (v1, with asymmetry)", "v1-noAsym": "Global spectrum $r^\\star$ (v1)",
           "v2": "Candidate granulometry (v2)", "CAL": f"\\textbf{{Calibrated MCD}} $(r_o,r_c)={best[1:]}$",
           "RegionGrow": "Region growing", "Otsu+Morph": "Otsu + morphology", "K-means": "$k$-means",
           "FCM": "Fuzzy $c$-means", "Chan-Vese": "Chan--Vese", "Watershed": "Watershed",
           "OR25": "Oracle $r_o=\\mathrm{round}(R_{eq}/4)$", "ORD": "Oracle $R_{eq}$ in Eq.~(\\ref{eq:radii})",
           "OR50": "Oracle $r_o=\\mathrm{round}(R_{eq}/2)$"}
    pv = {}
    for m in order[:-1]:
        d = (piv["CAL"] - piv[m]).dropna()
        pv[m] = wilcoxon(d[d != 0]).pvalue
    adj = holm(pv)
    body = []
    for m in order:
        g = test[test.name == m]
        mu, lo, hi = ci(g.dice, rng)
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

    # ---- Table: oracle ----
    body = []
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
        "Oracle per-slice radii from the reference tumour's equivalent radius $R_{eq}=\\sqrt{|T|/\\pi}$ (uses ground truth; an upper bound for any adaptive scale, not a method) against the calibrated fixed radius, on the test patients. $r_o$: median (IQR) over slices. $\\Delta$ and $p$ (uncorrected paired Wilcoxon) are relative to the calibrated radius.",
        "tab:oracle", "lcccc", r"Scale rule & $r_o$ & Dice [95\% CI] & $\Delta$ & $p$ \\", body))

    # ---- Table: size strata ----
    edges = np.quantile(test[test.name == "CAL"].gt_area, [0, 1 / 3, 2 / 3, 1])
    t = test.copy()
    t["tt"] = pd.cut(t.gt_area, edges, labels=["Small", "Medium", "Large"], include_lowest=True)
    body = []
    for tt, h in t.groupby("tt", observed=True):
        rng_ = f"{int(h.gt_area.min())}--{int(h.gt_area.max())}"
        first = True
        for m in ["RegionGrow", "v1-noAsym", "CAL", "OR25"]:
            g = h[h.name == m]
            R[f"size_{tt}_{m}"] = dict(n=len(g), dice=float(g.dice.mean()), sens=float(g.sensitivity.mean()),
                                       prec=float(g.precision.mean()), hd95=float(g.hd95.mean()))
            body.append(f"{tt + ' (' + rng_ + ')' if first else ''} & {lab[m]} & {len(g)} & {g.dice.mean():.3f} & "
                        f"{g.sensitivity.mean():.3f} & {g.precision.mean():.3f} & {g.hd95.mean():.1f} \\\\")
            first = False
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
    for m, c, ls_, lb in (("RegionGrow", "0.35", (0, (4, 2)), "Region growing (test)"),
                          ("v1-noAsym", "C3", (0, (1, 1.5)), "Global $r^\\star$, v1 (test)"),
                          ("OR25", "C4", (0, (6, 2, 1, 2)), "Oracle $R_{eq}/4$ (test)")):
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
        ax[k].plot(xx, xx / 4, "k--", lw=0.8, label="$R_{eq}/4$ (best oracle)")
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
