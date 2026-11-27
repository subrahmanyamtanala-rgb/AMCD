"""Pre-processing for brain MR slices: normalisation, skull stripping,
edge-preserving denoising and local contrast enhancement."""
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, morphology


def normalise(img, mask=None, p_lo=1.0, p_hi=99.0):
    """Robust percentile normalisation to [0, 1]."""
    img = img.astype(np.float64)
    vals = img[mask] if mask is not None and mask.any() else img[img > 0]
    if vals.size == 0:
        vals = img.ravel()
    lo, hi = np.percentile(vals, [p_lo, p_hi])
    out = (img - lo) / max(hi - lo, 1e-8)
    return np.clip(out, 0.0, 1.0)


def _largest_component(bw):
    lab, n = ndi.label(bw)
    if n == 0:
        return bw
    sizes = ndi.sum(bw, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def skull_strip(img, skull_stripped=False, r_open=None, r_erode=None):
    """Morphological brain-mask extraction.

    For volumes that are already skull-stripped (e.g. BraTS) the mask is the
    non-zero support. Otherwise: Otsu foreground -> opening -> largest
    component -> hole filling -> erosion that removes the scalp/skull rim.
    Radii scale with image size so that 256 and 512 px slices behave alike.
    """
    if skull_stripped:
        bw = img > 0
        bw = ndi.binary_fill_holes(_largest_component(bw))
        return bw
    h = max(img.shape)
    r_open = r_open or max(2, int(round(h / 128)))
    r_erode = r_erode or max(3, int(round(h / 40)))
    sm = filters.gaussian(img, sigma=1.0)
    fg = sm > 0.5 * filters.threshold_otsu(sm)
    fg = ndi.binary_opening(fg, structure=morphology.disk(r_open))
    # erosion disconnects the brain from scalp/skull through thin CSF/bone gaps
    core = ndi.binary_erosion(fg, structure=morphology.disk(r_erode))
    lab, n = ndi.label(core)
    if n == 0:
        return ndi.binary_fill_holes(fg)
    best, bs = 1, -1.0
    cy, cx = np.array(img.shape) / 2.0
    for k in range(1, n + 1):
        comp = lab == k
        area = comp.sum()
        filled = ndi.binary_fill_holes(comp).sum()
        # compact, central, large component = brain; rings (skull) have
        # area << filled area
        yy, xx = np.nonzero(comp)
        dc = np.hypot(yy.mean() - cy, xx.mean() - cx) / max(img.shape)
        s = area * (area / max(filled, 1)) * (1.0 - dc)
        if s > bs:
            best, bs = k, s
    brain = lab == best
    brain = ndi.binary_dilation(brain, structure=morphology.disk(r_erode)) & fg
    brain = ndi.binary_fill_holes(_largest_component(brain))
    brain = ndi.binary_erosion(brain, structure=morphology.disk(max(1, r_open)))
    return brain


def anisotropic_diffusion(img, mask=None, n_iter=10, gamma=0.2, kappa=None):
    """Perona-Malik diffusion (exponential conductance). The conduction
    parameter kappa is set adaptively from the median absolute gradient
    inside the brain when not supplied."""
    u = img.astype(np.float64).copy()
    for _ in range(n_iter):
        dn = np.roll(u, -1, 0) - u
        ds = np.roll(u, 1, 0) - u
        de = np.roll(u, -1, 1) - u
        dw = np.roll(u, 1, 1) - u
        if kappa is None:
            g = np.abs(np.concatenate([dn.ravel(), de.ravel()]))
            if mask is not None:
                g = np.abs(np.concatenate([dn[mask], de[mask]]))
            k = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-6
            k = max(k, 1e-3)
        else:
            k = kappa
        c = lambda d: np.exp(-(d / k) ** 2)
        u = u + gamma * (c(dn) * dn + c(ds) * ds + c(de) * de + c(dw) * dw)
    return u


def enhance(img, mask, clip_limit=0.01):
    """CLAHE restricted to the brain mask."""
    eq = exposure.equalize_adapthist(np.clip(img, 0, 1), clip_limit=clip_limit)
    out = np.where(mask, eq, 0.0)
    return out


def preprocess(img, skull_stripped=False, diffusion_iter=10, use_clahe=True, brain_mask=None,
               clahe_clip=0.01):
    """Full pre-processing chain. Returns (enhanced image, brain mask).
    brain_mask: optional externally computed brain mask (e.g. from a validated
    skull-stripping tool); when given it replaces the morphological stripping."""
    x = normalise(img)
    if brain_mask is not None:
        brain = np.asarray(brain_mask, dtype=bool)
        if brain.shape != x.shape:
            raise ValueError("brain_mask shape %s != image shape %s" % (brain.shape, x.shape))
    else:
        brain = skull_strip(x, skull_stripped=skull_stripped)
    x = normalise(img, brain)
    x = np.where(brain, x, 0.0)
    x = anisotropic_diffusion(x, brain, n_iter=diffusion_iter)
    x = np.clip(x, 0, 1)
    if use_clahe:
        x = enhance(x, brain, clip_limit=clahe_clip)
    return x, brain
