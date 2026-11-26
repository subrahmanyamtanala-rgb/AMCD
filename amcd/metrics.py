"""Overlap and boundary metrics (Taha & Hanbury, 2015)."""
import numpy as np
from scipy import ndimage as ndi


def confusion(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    return tp, fp, fn, tn


def _surface(m):
    return m & ~ndi.binary_erosion(m, structure=np.ones((3, 3)))


def surface_distances(pred, gt, spacing=(1.0, 1.0)):
    sp, sg = _surface(pred.astype(bool)), _surface(gt.astype(bool))
    if not sp.any() or not sg.any():
        return None
    dt_g = ndi.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~sp, sampling=spacing)
    return dt_g[sp], dt_p[sg]


def all_metrics(pred, gt, spacing=(1.0, 1.0)):
    tp, fp, fn, tn = confusion(pred, gt)
    eps = 1e-12
    out = dict(
        dice=2 * tp / (2 * tp + fp + fn + eps) if (tp + fp + fn) else 1.0,
        jaccard=tp / (tp + fp + fn + eps) if (tp + fp + fn) else 1.0,
        sensitivity=tp / (tp + fn + eps) if (tp + fn) else np.nan,
        specificity=tn / (tn + fp + eps),
        precision=tp / (tp + fp + eps) if (tp + fp) else np.nan,
        accuracy=(tp + tn) / (tp + tn + fp + fn + eps),
    )
    sd = surface_distances(pred, gt, spacing)
    if sd is None:
        out.update(hd95=np.nan, assd=np.nan)
    else:
        a, b = sd
        out["hd95"] = float(max(np.percentile(a, 95), np.percentile(b, 95)))
        out["assd"] = float((a.sum() + b.sum()) / (a.size + b.size))
    return out
