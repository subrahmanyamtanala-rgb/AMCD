#!/usr/bin/env python3
"""Shape descriptors of the reference whole tumour on the evaluated BraTS slice
(the largest-tumour axial slice, exactly as in the experiments). Reads only the
segmentation files; runs in a few minutes.

python scripts/gt_shape_descriptors.py --root /data/BraTS2021_Training --out results/brats_shape
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import nibabel as nib
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for c in sorted(d for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d)):
        sg = glob.glob(os.path.join(c, "*_seg.nii*"))
        if not sg:
            continue
        seg = np.asanyarray(nib.load(sg[0]).dataobj) > 0
        k = int(np.argmax(seg.sum(axis=(0, 1))))          # same slice as iter_brats(slices="max")
        m = np.rot90(seg[:, :, k])
        cid = os.path.basename(c)
        lab = measure.label(m)
        props = measure.regionprops(m.astype(np.uint8))
        p = props[0]
        maj = getattr(p, "axis_major_length", None)
        maj = maj if maj is not None else p.major_axis_length
        mnr = getattr(p, "axis_minor_length", None)
        mnr = mnr if mnr is not None else p.minor_axis_length
        edt = ndi.distance_transform_edt(m)
        area = int(m.sum())
        rows.append(dict(id=f"{cid}_z{k:03d}", patient=cid, area=area, r_eq=float(np.sqrt(area / np.pi)),
                         r_inscribed=float(edt.max()), r_mean_thickness=float(edt[m].mean()),
                         major_axis=float(maj), minor_axis=float(mnr),
                         elongation=float(maj / max(mnr, 1e-6)),
                         solidity=float(p.solidity), n_components=int(lab.max()),
                         perimeter_ratio=float(p.perimeter / (2 * np.sqrt(np.pi * area)))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "shape.csv"), index=False)
    print(f"wrote {len(out)} rows to {os.path.join(a.out, 'shape.csv')}")


if __name__ == "__main__":
    main()
