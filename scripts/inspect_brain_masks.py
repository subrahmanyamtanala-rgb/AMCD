#!/usr/bin/env python3
"""Diagnose brain-extraction failures on Figshare slices.

For each slice it reports how much of the reference tumour lies inside the
automatic brain mask (gt_in_brain) and whether the region AMCD selected lies
inside or outside the brain, and saves an overlay montage.

python scripts/inspect_brain_masks.py --root /data/figshare \
       --results results/figshare --out results/figshare/brainmask_check
By default it checks the slices on which AMCD scored Dice = 0.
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
from scipy import ndimage as ndi  # noqa: E402
from skimage import measure  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment  # noqa: E402
from amcd.datasets import iter_figshare  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true", help="check every slice in per_slice.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "per_slice.csv"))
    amcd = df[df.method == "AMCD"]
    ids = set(amcd.id if a.all else amcd[amcd.dice == 0].id)
    rows, panels = [], []
    for s in iter_figshare(a.root):
        if s["id"] not in ids:
            continue
        r = amcd_segment(s["image"], AMCDConfig(), keep_stages=True)
        brain, gt, pred = r.stages["brain"], s["mask"], r.raw_mask
        # how far outside the brain the chosen region sits
        inner = ndi.binary_erosion(brain, iterations=5)
        rows.append(dict(
            id=s["id"], label=s["label"],
            brain_frac_of_image=brain.mean(),
            gt_in_brain=(gt & brain).sum() / max(gt.sum(), 1),
            pred_in_inner_brain=(pred & inner).sum() / max(pred.sum(), 1),
            pred_gt_centroid_dist_px=(np.hypot(*(np.array(ndi.center_of_mass(pred)) - np.array(ndi.center_of_mass(gt))))
                                      if pred.any() else np.nan)))
        panels.append((s, brain, pred))
        if len(rows) == len(ids):
            break
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "brainmask_check.csv"), index=False)
    print(res.describe().round(3).to_string())
    print("\nslices with <90% of GT inside the brain mask:", (res.gt_in_brain < 0.9).sum(), "/", len(res))
    print("slices whose selected region is mostly (>50%) outside the inner brain:",
          (res.pred_in_inner_brain < 0.5).sum(), "/", len(res))
    for k in range(0, len(panels), 16):
        chunk = panels[k:k + 16]
        fig, axs = plt.subplots(4, 4, figsize=(10, 10))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (s, brain, pred) in zip(axs.ravel(), chunk):
            ax.imshow(s["image"], cmap="gray")
            for m, c in ((brain, "c"), (s["mask"], "g"), (pred, "r")):
                for ct in measure.find_contours(m.astype(float), 0.5):
                    ax.plot(ct[:, 1], ct[:, 0], c, lw=0.7)
            ax.set_title(f"{s['id']} ({s['label']})", fontsize=7)
        fig.suptitle("cyan: brain mask, green: reference, red: selected region (MCD, v1 configuration)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"montage_{k // 16:02d}.png"), dpi=110)
        plt.close(fig)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
