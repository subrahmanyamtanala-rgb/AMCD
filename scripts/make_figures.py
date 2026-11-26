#!/usr/bin/env python3
"""Result figures for the manuscript (overwrites the placeholder PDFs in
manuscript/figures/).

python scripts/make_figures.py --results results/figshare --dataset figshare --root /data/figshare
python scripts/make_figures.py --results results/brats    --dataset brats    --root /data/BraTS2021_Training
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve, roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment, BASELINES  # noqa: E402
from amcd.datasets import iter_figshare, iter_brats  # noqa: E402

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
MAIN = ["Otsu+Morph", "K-means", "FCM", "Chan-Vese", "Watershed", "RegionGrow", "AMCD"]


def boxplot(df, out, tag):
    pos = df[df.has_tumour == 1]
    data = [pos[pos.method == m].dice.dropna().values for m in MAIN]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.55)
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor("#2a6f97" if MAIN[k] == "AMCD" else "#d9d9d9")
    ax.set_xticks(range(1, len(MAIN) + 1), MAIN, rotation=20)
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_box_{tag}.pdf"))
    plt.close(fig)


def rstar_plot(df, out, tag):
    a = df[(df.method == "AMCD") & (df.has_tumour == 1)]
    req = np.sqrt(a.gt_area / np.pi)
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    ax.scatter(req, a.r_star, s=4, alpha=0.4, color="#2a6f97")
    rho = pd.Series(req.values).corr(pd.Series(a.r_star.values), method="spearman")
    ax.set_xlabel("GT equivalent radius (px)")
    ax.set_ylabel(r"adaptive scale $r^\star$ (px)")
    ax.set_title(f"Spearman $\\rho$ = {rho:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_rstar_{tag}.pdf"))
    plt.close(fig)


def roc_plot(df, out, calib_frac=0.2):
    """ROC on the same test patients as the detection table (patients not in
    the 20% calibration split), so the AUC matches Table 'tab:detection'."""
    import hashlib
    a = df[df.method == "AMCD"]
    h = a.patient.apply(lambda p: int(hashlib.md5(str(p).encode()).hexdigest(), 16) % 100)
    a = a[h >= calib_frac * 100]
    if a.has_tumour.nunique() < 2:
        return
    fpr, tpr, _ = roc_curve(a.has_tumour, a.score)
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.plot(fpr, tpr, color="#2a6f97", label=f"AMCD (AUC={roc_auc_score(a.has_tumour, a.score):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_roc_brats.pdf"))
    plt.close(fig)


def qualitative(df, args, out, tag, n=4):
    """Pick cases at the 90th, 60th, 30th and 10th Dice percentile of AMCD
    (so the figure is not cherry-picked) and overlay contours."""
    from skimage import measure
    a = df[(df.method == "AMCD") & (df.has_tumour == 1)].sort_values("dice")
    qs = [0.9, 0.6, 0.3, 0.1][:n]
    ids = [a.iloc[int(q * (len(a) - 1))].id for q in qs]
    it = iter_figshare(args.root) if args.dataset == "figshare" else iter_brats(args.root, n_negative=0)
    id_set = set(ids)
    found = {}
    for s in it:
        if s["id"] in id_set:
            found[s["id"]] = s
            if len(found) == len(id_set):
                break
    cols = ["AMCD", "Chan-Vese", "FCM"]
    fig, axs = plt.subplots(len(ids), len(cols) + 1, figsize=(7, 1.8 * len(ids)))
    for i, sid in enumerate(ids):
        s = found[sid]
        img = s["image"]
        axs[i, 0].imshow(img, cmap="gray")
        for c in measure.find_contours(s["mask"].astype(float), 0.5):
            axs[i, 0].plot(c[:, 1], c[:, 0], "g", lw=0.8)
        axs[i, 0].set_ylabel(f"Dice={a.set_index('id').dice[sid]:.2f}", fontsize=8)
        for j, m in enumerate(cols, 1):
            pred = (amcd_segment(img, AMCDConfig(skull_stripped=s["skull_stripped"])).raw_mask
                    if m == "AMCD" else BASELINES[m](img, skull_stripped=s["skull_stripped"]))
            axs[i, j].imshow(img, cmap="gray")
            for c in measure.find_contours(s["mask"].astype(float), 0.5):
                axs[i, j].plot(c[:, 1], c[:, 0], "g", lw=0.6)
            for c in measure.find_contours(pred.astype(float), 0.5):
                axs[i, j].plot(c[:, 1], c[:, 0], "r", lw=0.8)
            if i == 0:
                axs[i, j].set_title(m, fontsize=9)
        if i == 0:
            axs[i, 0].set_title("Image + GT", fontsize=9)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_qual_{tag}.pdf"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--dataset", choices=["figshare", "brats"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "out", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(os.path.join(args.results, "per_slice.csv"))
    boxplot(df, args.out, args.dataset)
    rstar_plot(df, args.out, args.dataset)
    if args.dataset == "brats":
        roc_plot(df, args.out)
    qualitative(df, args, args.out, args.dataset)
    print("figures written to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
