"""Data loaders.

* Figshare brain-tumour dataset (Cheng et al., 2015): 3064 T1-weighted
  contrast-enhanced slices stored as MATLAB v7.3 .mat files containing
  cjdata.image, cjdata.tumorMask, cjdata.label (1 meningioma, 2 glioma,
  3 pituitary), cjdata.PID.
* BraTS 2021 (or later) training data: one folder per case with
  *_flair.nii.gz and *_seg.nii.gz; whole tumour = seg > 0.
* A synthetic phantom used only for unit tests and for illustrating the
  processing stages. It is NOT used to report any performance figure.
"""
import glob
import os
import numpy as np

LABELS_FIGSHARE = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def iter_figshare(root):
    import h5py
    files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
                   if os.path.splitext(os.path.basename(p))[0].isdigit() else 0)
    for f in files:
        with h5py.File(f, "r") as h:
            d = h["cjdata"]
            img = np.array(d["image"], dtype=np.float64).T
            msk = np.array(d["tumorMask"], dtype=bool).T
            lab = int(np.array(d["label"]).squeeze())
            pid = "".join(chr(int(c)) for c in np.array(d["PID"]).ravel()) if "PID" in d else ""
        yield dict(id=os.path.basename(f), image=img, mask=msk,
                   label=LABELS_FIGSHARE.get(lab, str(lab)), patient=pid,
                   spacing=(1.0, 1.0), skull_stripped=False, has_tumour=True)


def _resample(img, msk, factor):
    """Resample a 1 mm slice by `factor` (2 -> 0.5 mm pixels, 0.5 -> 2 mm pixels):
    linear for the image, nearest for the mask."""
    from scipy import ndimage as ndi
    if factor == 1:
        return img, msk
    return ndi.zoom(img, factor, order=1), ndi.zoom(msk.astype(np.uint8), factor, order=0).astype(bool)


def iter_brats(root, modality="flair", slices="max", min_area=100,
               n_negative=1, rng_seed=0, resample=1.0):
    """Yield axial 2-D slices from BraTS cases.

    slices = "max"   -> slice with the largest whole-tumour area per case
           = "all"   -> every slice whose tumour area >= min_area
    n_negative       -> additionally yield that many tumour-free slices per
                        case (inside the brain) for the detection study.
    """
    import nibabel as nib
    rng = np.random.default_rng(rng_seed)
    cases = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    for c in cases:
        im_p = glob.glob(os.path.join(c, f"*_{modality}.nii*"))
        sg_p = glob.glob(os.path.join(c, "*_seg.nii*"))
        if not im_p:  # BraTS 2023+ naming (e.g. BraTS-Africa): <case>-t2f.nii.gz, <case>-seg.nii.gz
            alias = {"flair": "t2f", "t1ce": "t1c", "t1": "t1n", "t2": "t2w"}.get(modality, modality)
            im_p = glob.glob(os.path.join(c, f"*-{alias}.nii*"))
        if not sg_p:
            sg_p = glob.glob(os.path.join(c, "*-seg.nii*"))
        if not im_p or not sg_p:
            continue
        vol = np.asanyarray(nib.load(im_p[0]).dataobj).astype(np.float64)
        seg = np.asanyarray(nib.load(sg_p[0]).dataobj) > 0
        sp = nib.load(im_p[0]).header.get_zooms()[:2]
        area = seg.sum(axis=(0, 1))
        brain_area = (vol > 0).sum(axis=(0, 1))
        if slices == "max":
            idx = [int(np.argmax(area))]
        elif slices == "brain":
            # label-free candidate slices: every axial slice with at least half of the
            # case's maximal brain area (tumour present or not); used to choose a slice
            # by the pipeline's own candidate score instead of the reference labels
            idx = sorted(set(int(k) for k in np.where(brain_area >= 0.5 * brain_area.max())[0])
                         | ({int(np.argmax(area))} if area.max() > 0 else set()))
        else:
            idx = [int(k) for k in np.where(area >= min_area)[0]]
        cid = os.path.basename(c)
        for k in idx:
            im_k, ms_k = _resample(np.rot90(vol[:, :, k]), np.rot90(seg[:, :, k]), resample)
            yield dict(id=f"{cid}_z{k:03d}", image=im_k, mask=ms_k, label="glioma", patient=cid,
                       spacing=tuple(float(s) / resample for s in sp), skull_stripped=True,
                       has_tumour=bool(ms_k.any()), slice_index=k, case_max_slice=int(np.argmax(area)))
        neg = np.where((area == 0) & (brain_area > 0.5 * brain_area.max()))[0]
        if n_negative and neg.size and slices != "brain":
            for k in rng.choice(neg, size=min(n_negative, neg.size), replace=False):
                k = int(k)
                im_k, ms_k = _resample(np.rot90(vol[:, :, k]), np.zeros_like(np.rot90(seg[:, :, k])), resample)
                yield dict(id=f"{cid}_z{k:03d}_neg", image=im_k,
                           mask=ms_k, label="none",
                           patient=cid, spacing=tuple(float(s) / resample for s in sp),
                           skull_stripped=True, has_tumour=False)


def synthetic_phantom(n=256, seed=0, tumour=True, skull=True, noise=0.04, lesion_scale=1.0):
    """Synthetic axial-like slice: skull ring, CSF, GM/WM texture, an
    irregular hyperintense lesion, smooth bias field and Rician noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    r = np.sqrt((xx / 0.38) ** 2 + (yy / 0.45) ** 2)
    brain = r < 0.86
    img = np.zeros((n, n))
    from scipy import ndimage as ndi
    tex = ndi.gaussian_filter(rng.standard_normal((n, n)), 6)
    tex = tex / np.abs(tex).max()
    wm = (r < 0.62) & (tex > -0.15)
    img[brain] = 0.42
    img[wm] = 0.55
    img[(r > 0.80) & brain] = 0.18  # CSF rim
    ventr = ((xx / 0.06) ** 2 + ((yy + 0.02) / 0.14) ** 2) < 1
    img[ventr] = 0.15
    if skull:
        ring = (r >= 0.90) & (r < 1.02)
        img[ring] = 0.85
        scalp = (r >= 1.02) & (r < 1.08)
        img[scalp] = 0.35
    gt = np.zeros((n, n), bool)
    if tumour:
        cx, cy = rng.uniform(0.08, 0.18) * rng.choice([-1, 1]), rng.uniform(-0.15, 0.15)
        th = np.arctan2(yy - cy, xx - cx)
        rad = 0.085 * lesion_scale * (1 + 0.18 * np.sin(3 * th + rng.uniform(0, 6)) + 0.10 * np.sin(5 * th))
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        gt = dist < rad
        edema = dist < rad * 1.35
        img[edema & brain & ~gt] = 0.66
        img[gt] = 0.88 + 0.05 * tex[gt]
    bias = 1 + 0.12 * (xx + 0.6 * yy)
    img = img * bias + 0.03 * tex
    re = img + noise * rng.standard_normal((n, n))
    im = noise * rng.standard_normal((n, n))
    img = np.sqrt(re ** 2 + im ** 2)
    return img, gt
