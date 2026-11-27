"""Image-adaptive structuring-element scale from the morphological pattern
spectrum (granulometry) of the bright-structure map."""
import numpy as np
from skimage import morphology


def _disk(radius):
    """Exact cross-decomposed disk footprint when supported by scikit-image."""
    try:
        return morphology.disk(int(radius), decomposition="crosses")
    except TypeError:
        return morphology.disk(int(radius))


def opening_by_reconstruction(f, radius):
    if radius < 1:
        return f.copy()
    seed = morphology.erosion(f, _disk(radius))
    return morphology.reconstruction(seed, f, method="dilation")


def closing_by_reconstruction(f, radius):
    if radius < 1:
        return f.copy()
    seed = morphology.dilation(f, _disk(radius))
    return morphology.reconstruction(seed, f, method="erosion")


def pattern_spectrum(f, mask, r_max=40, step=2, use_reconstruction=False):
    """Discrete pattern spectrum PS(r) = sum_{mask} [gamma_r f - gamma_{r+s} f],
    normalised to unit sum. With plain openings (default) the spectrum
    reflects the width of bright objects; openings-by-reconstruction would
    only register objects that vanish completely, which is coarser."""
    radii = np.arange(0, r_max + step, step)
    nonneg = bool(np.all(f >= 0))
    vols = []
    for r in radii:
        if r == 0:
            g = f
        elif use_reconstruction:
            g = opening_by_reconstruction(f, int(r))
        else:
            g = morphology.opening(f, _disk(r))
        v = float(g[mask].sum())
        vols.append(v)
        # For non-negative f, gamma_r(f) is non-increasing in r; once it vanishes
        # inside the mask, all larger radii also yield zero volume.
        if nonneg and v <= 0.0:
            vols.extend([0.0] * (len(radii) - len(vols)))
            break
    vols = np.asarray(vols)
    ps = np.maximum(vols[:-1] - vols[1:], 0.0)
    if ps.sum() > 0:
        ps = ps / ps.sum()
    return radii[:-1], ps


def adaptive_radius(f, mask, r_min=2, r_max=None, step=2, q=0.85):
    """Dominant bright-object scale r*.

    The bright map is the upper tail (>= q-quantile within the brain) of the
    pre-processed image, so the spectrum is driven by hyperintense structures
    rather than the whole parenchyma. r* is the pattern-spectrum-weighted
    mean radius beyond r_min (the first bins describe noise and vessels).
    """
    h = max(f.shape)
    r_max = r_max or max(8, int(h / 8))
    thr = np.quantile(f[mask], q) if mask.any() else 0.5
    bright = np.where(mask & (f >= thr), f, 0.0)
    radii, ps = pattern_spectrum(bright, mask, r_max=r_max, step=step)
    sel = radii >= r_min
    if ps[sel].sum() <= 0:
        return float(r_min), radii, ps
    r_star = float((radii[sel] * ps[sel]).sum() / ps[sel].sum())
    return max(float(r_min), r_star), radii, ps


def derive_radii(r_star, h):
    """Map r* to the operator radii used by the pipeline.

    r_o : radius of the ASF (opening and closing by reconstruction); suppresses
          bright structures narrower than the tumour, e.g. vessels, choroid plexus
    r_c : candidate-cleaning radius: binary opening of the thresholded mask;
          also sets the initial-contour band d = r_c + 3 and the MGAC budget
    """
    lo = max(2, int(round(h / 256)))
    r_o = int(np.clip(round(0.5 * r_star), lo, max(lo, h // 24)))
    r_c = int(np.clip(round(0.25 * r_star), 1, max(1, h // 48)))
    return r_o, r_c


def candidate_radius(seed, max_bins=16):
    """Tumour-specific scale (AMCD v2): binary granulometry of the selected
    candidate region S. PS_S(r) = |gamma_r S| - |gamma_{r+s} S| for r up to the
    maximal inscribed radius; returns the PS-weighted mean radius. For a disk
    of radius R the spectrum is concentrated at R, so the estimate follows the
    lesion's own width rather than that of other bright tissue."""
    from scipy import ndimage as ndi
    seed = seed.astype(bool)
    if not seed.any():
        return float("nan"), None, None
    r_max = int(np.ceil(ndi.distance_transform_edt(seed).max()))
    if r_max < 1:
        return 0.5, None, None
    step = max(1, int(np.ceil(r_max / max_bins)))
    radii = np.arange(0, r_max + step + 1, step)
    # crop to the bounding box (+margin) for speed
    ys, xs = np.nonzero(seed)
    m = r_max + step + 2
    y0, y1 = max(0, ys.min() - m), min(seed.shape[0], ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(seed.shape[1], xs.max() + m + 1)
    S = seed[y0:y1, x0:x1]
    vols = []
    for r in radii:
        if r == 0:
            vols.append(float(S.sum()))
            continue
        v = float(morphology.opening(S, _disk(r)).sum())
        vols.append(v)
        if v == 0:
            vols.extend([0.0] * (len(radii) - len(vols)))
            break
    vols = np.asarray(vols)
    ps = np.maximum(vols[:-1] - vols[1:], 0.0)
    if ps.sum() <= 0:
        return float(r_max), radii[:-1], ps
    ps = ps / ps.sum()
    return float((radii[:-1] * ps).sum()), radii[:-1], ps
