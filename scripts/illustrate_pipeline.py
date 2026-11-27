#!/usr/bin/env python3
"""Illustrate the MCD processing stages on a SYNTHETIC phantom at the calibrated
operating point (r_o, r_c) = (8, 1), the configuration reported in the scale study. These figures show what each stage does; they are
not evidence of segmentation accuracy on clinical data."""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage import measure  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment  # noqa: E402
from amcd.datasets import synthetic_phantom  # noqa: E402

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "out", "figures")
os.makedirs(out, exist_ok=True)

img, gt = synthetic_phantom(256, seed=3)
CAL8 = AMCDConfig(adaptive_se=False, fixed_r_o=8, fixed_r_c=1, use_asymmetry=False)
r = amcd_segment(img, CAL8, keep_stages=True)
S = r.stages
panels = [
    ("(a) input (synthetic)", img, "gray"),
    ("(b) brain mask", S["brain"], "gray"),
    ("(c) diffusion + CLAHE", S["pre"], "gray"),
    (f"(d) ASF by reconstr., $r_o$={r.r_o}", S["asf"], "gray"),
    (f"(e) multi-Otsu, opened ($r_c$={r.r_c})", S["cand"], "gray"),
    ("(f) multi-scale gradient $G$", S["G"], "magma"),
    ("(g) edge-stopping map $g$", S["g"], "viridis"),
    ("(h) band $u_0$, result, reference", img, "gray"),
]
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9))
for ax, (t, v, cm) in zip(axs.ravel(), panels):
    ax.imshow(v, cmap=cm)
    ax.set_title(t, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
ax = axs.ravel()[-1]
for c in measure.find_contours(S["init"].astype(float), 0.5):
    ax.plot(c[:, 1], c[:, 0], "y--", lw=0.7)
for c in measure.find_contours(gt.astype(float), 0.5):
    ax.plot(c[:, 1], c[:, 0], "g", lw=0.9)
for c in r.contours:
    ax.plot(c[:, 1], c[:, 0], "r", lw=0.9)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_stages_synthetic.pdf"))
fig.savefig(os.path.join(out, "fig_stages_synthetic.png"), dpi=200)
plt.close(fig)

# pattern spectra for a small and a large synthetic lesion
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for seed, n, lab in ((3, 256, "phantom A"), (0, 256, "phantom B")):
    im, _ = synthetic_phantom(n, seed=seed)
    rr = amcd_segment(im, keep_stages=True)
    ax.plot(rr.stages["radii"], rr.stages["ps"], marker="o", ms=3,
            label=f"{lab}: $r^\\star$={rr.r_star:.1f}")
    ax.axvline(rr.r_star, ls=":", lw=0.8, color=ax.lines[-1].get_color())
ax.set_xlabel("opening radius $r$ (px)")
ax.set_ylabel("normalised $PS(r)$")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_pattern_spectrum.pdf"))
plt.close(fig)
print("synthetic illustration: r*=%.2f r_o=%d r_c=%d" % (r.r_star, r.r_o, r.r_c))
