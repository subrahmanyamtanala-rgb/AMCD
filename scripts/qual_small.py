#!/usr/bin/env python3
"""Qualitative small-tumour examples on BraTS test patients: the calibrated MCD
(8,1), the label-free two-level choice and region growing, on small-tertile
patients at the 10th/30th/50th/70th/90th percentile of the calibrated Dice
(chosen by percentile, not by hand).

python scripts/qual_small.py --root /data/BraTS2021_Training --results results --out out/figures
"""
import argparse
import hashlib
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage import measure  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment, BASELINES  # noqa: E402
from amcd.datasets import iter_brats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="out/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = pd.read_csv(os.path.join(a.results, "brats_rev2", "per_slice.csv"))
    c = r[(r.method == "R08") & (r.has_tumour == 1)].copy()
    c = c[c.patient.astype(str).apply(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 100) >= 20]
    small = c[c.gt_area <= c.gt_area.quantile(1 / 3)].sort_values("dice")
    ids = [small.iloc[int(q * (len(small) - 1))].id for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
    found = {s["id"]: s for s in iter_brats(a.root, n_negative=0) if s["id"] in ids}
    cfgs = [("Calibrated (8,1)", AMCDConfig(skull_stripped=True, adaptive_se=False, fixed_r_o=8, fixed_r_c=1, use_asymmetry=False)),
            ("Fixed (6,1)", AMCDConfig(skull_stripped=True, adaptive_se=False, fixed_r_o=6, fixed_r_c=1, use_asymmetry=False))]
    fig, axs = plt.subplots(len(ids), 4, figsize=(7.2, 1.85 * len(ids)))
    for i, sid in enumerate(ids):
        s = found[sid]
        img, gt = s["image"], s["mask"]
        ys, xs = np.nonzero(gt)
        cy, cx = int(ys.mean()), int(xs.mean())
        h = 45
        y0, y1, x0, x1 = max(0, cy - h), cy + h, max(0, cx - h), cx + h
        panels = [("Image + reference", None)] + [(n, amcd_segment(img, cf).raw_mask) for n, cf in cfgs] + \
                 [("Region growing", BASELINES["RegionGrow"](img, skull_stripped=True))]
        for j, (name, pr) in enumerate(panels):
            ax = axs[i, j]
            ax.imshow(img[y0:y1, x0:x1], cmap="gray")
            for ct in measure.find_contours(gt[y0:y1, x0:x1].astype(float), 0.5):
                ax.plot(ct[:, 1], ct[:, 0], "g", lw=0.8)
            if pr is not None:
                for ct in measure.find_contours(pr[y0:y1, x0:x1].astype(float), 0.5):
                    ax.plot(ct[:, 1], ct[:, 0], "r", lw=0.8)
                tp = (pr & gt).sum()
                ax.set_xlabel(f"Dice {2 * tp / max(pr.sum() + gt.sum(), 1):.2f}", fontsize=7)
            if i == 0:
                ax.set_title(name, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        axs[i, 0].set_ylabel(f"{int(gt.sum())} mm$^2$", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_small_qual.pdf"), dpi=300)
    print("wrote", os.path.join(a.out, "fig_small_qual.pdf"))


if __name__ == "__main__":
    main()
