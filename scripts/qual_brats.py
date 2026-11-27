#!/usr/bin/env python3
"""Qualitative BraTS test examples across all tumour sizes (replaces the v1
fig_qual_brats.pdf). Rows: test patients at the 10th/30th/50th/70th/90th
percentile of the calibrated MCD Dice, chosen by percentile, not by hand.
Columns: FLAIR + reference, calibrated MCD (8,1) as reported, the simplified MCD
frozen on the calibration patients (results/frozen_configs.json; falls back to MCD
(8,1) without CLAHE if no frozen file exists), and region growing with the tolerance
calibrated on the calibration patients (k = 2, sigma = 2). Masks are the evaluated ones
(raw_mask, i.e. post-processed, before the detection gate).

python scripts/qual_brats.py --root /data/BraTS2021_Training --results results --out out/figures
"""
import argparse
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage import measure  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment  # noqa: E402
from amcd.baselines import region_growing  # noqa: E402
from amcd.datasets import iter_brats  # noqa: E402

PCT = (0.1, 0.3, 0.5, 0.7, 0.9)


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
    c = c.sort_values("dice")
    ids = [c.iloc[int(q * (len(c) - 1))].id for q in PCT]
    found = {s["id"]: s for s in iter_brats(a.root, n_negative=0) if s["id"] in ids}
    base = dict(skull_stripped=True, adaptive_se=False, fixed_r_o=8, fixed_r_c=1, use_asymmetry=False)
    fzp = os.path.join(a.results, "frozen_configs.json")
    if os.path.exists(fzp):
        fz = json.load(open(fzp))["SMCD"]
        alt = (f"Simplified MCD ({fz['r_o']},{fz['r_c']})", dict(fz["config"], skull_stripped=True))
    else:
        alt = ("MCD (8,1), no CLAHE", dict(base, use_clahe=False))
    cols = [("Calibrated MCD (8,1)", lambda im: amcd_segment(im, AMCDConfig(**base)).raw_mask),
            (alt[0], lambda im: amcd_segment(im, AMCDConfig(**alt[1])).raw_mask),
            ("Region growing (calibrated)", lambda im: region_growing(im, skull_stripped=True, tol_k=2.0, sigma=2.0))]
    fig, axs = plt.subplots(len(ids), 4, figsize=(7.2, 1.85 * len(ids)))
    for i, (sid, q) in enumerate(zip(ids, PCT)):
        s = found[sid]
        img, gt = s["image"], s["mask"].astype(bool)
        ys, xs = np.nonzero(gt)
        h = max(45, int(0.75 * max(np.ptp(ys), np.ptp(xs))) + 15)
        cy, cx = int(ys.mean()), int(xs.mean())
        y0, y1 = max(0, cy - h), min(img.shape[0], cy + h)
        x0, x1 = max(0, cx - h), min(img.shape[1], cx + h)
        panels = [("FLAIR + reference", None)] + [(n, f(img)) for n, f in cols]
        for j, (name, pr) in enumerate(panels):
            ax = axs[i, j]
            ax.imshow(img[y0:y1, x0:x1], cmap="gray")
            for ct in measure.find_contours(gt[y0:y1, x0:x1].astype(float), 0.5):
                ax.plot(ct[:, 1], ct[:, 0], "g", lw=0.8)
            if pr is not None:
                pr = pr.astype(bool)
                for ct in measure.find_contours(pr[y0:y1, x0:x1].astype(float), 0.5):
                    ax.plot(ct[:, 1], ct[:, 0], "r", lw=0.8)
                ax.set_xlabel(f"Dice {2 * (pr & gt).sum() / max(pr.sum() + gt.sum(), 1):.2f}", fontsize=7)
            if i == 0:
                ax.set_title(name, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        axs[i, 0].set_ylabel(f"P{int(100 * q)}, {int(gt.sum())} mm$^2$", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_qual_brats.pdf"), dpi=300)
    print("wrote", os.path.join(a.out, "fig_qual_brats.pdf"))


if __name__ == "__main__":
    main()
