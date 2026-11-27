"""Classical unsupervised baselines. All share the same pre-processing and
the same "most-likely tumour component" selection rule (brightest large
component), so differences come from the segmentation core only."""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation
from sklearn.cluster import KMeans

from .preprocess import preprocess


def _pick(bw, X, brain, min_frac=0.002):
    lab = measure.label(bw & brain)
    best, bs = None, -1
    for p in measure.regionprops(lab, intensity_image=X):
        if p.area < min_frac * brain.sum():
            continue
        s = p.mean_intensity * np.sqrt(p.area)
        if s > bs:
            best, bs = p.label, s
    return lab == best if best is not None else np.zeros_like(bw)


def otsu_morph(img, skull_stripped=False, brain_mask=None, r=3):
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    t = filters.threshold_otsu(X[brain])
    bw = ndi.binary_opening(X > t, structure=morphology.disk(r))
    bw = ndi.binary_fill_holes(ndi.binary_closing(bw, structure=morphology.disk(r)))
    # Otsu on the whole brain is bimodal (GM/WM); take the upper half of the
    # foreground to approximate a lesion threshold
    t2 = filters.threshold_otsu(X[bw & brain]) if (bw & brain).sum() > 10 else t
    bw = ndi.binary_opening(X > t2, structure=morphology.disk(r))
    return _pick(ndi.binary_fill_holes(bw), X, brain)


def kmeans_seg(img, skull_stripped=False, brain_mask=None, k=4, seed=0):
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    v = X[brain].reshape(-1, 1)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(v)
    top = int(np.argmax(km.cluster_centers_.ravel()))
    lab = np.full(X.shape, -1)
    lab[brain] = km.labels_
    bw = ndi.binary_fill_holes(ndi.binary_opening(lab == top, structure=morphology.disk(2)))
    return _pick(bw, X, brain)


def fcm_seg(img, skull_stripped=False, brain_mask=None, c=4, m=2.0, n_iter=60, seed=0):
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    v = X[brain].ravel()
    rng = np.random.default_rng(seed)
    centers = np.sort(rng.choice(v, c, replace=False))
    for _ in range(n_iter):
        d = np.abs(v[:, None] - centers[None, :]) + 1e-9
        u = 1.0 / (d ** (2 / (m - 1)) * np.sum(d ** (-2 / (m - 1)), axis=1, keepdims=True))
        um = u ** m
        new = (um * v[:, None]).sum(0) / um.sum(0)
        if np.allclose(new, centers, atol=1e-5):
            centers = new
            break
        centers = new
    top = int(np.argmax(centers))
    bwv = np.argmax(u, axis=1) == top
    bw = np.zeros(X.shape, bool)
    bw[brain] = bwv
    bw = ndi.binary_fill_holes(ndi.binary_opening(bw, structure=morphology.disk(2)))
    return _pick(bw, X, brain)


def chan_vese_seg(img, skull_stripped=False, brain_mask=None, n_iter=150):
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    X0 = np.where(brain, X, X[brain].mean())  # neutral fill keeps background out of the fit
    ls = segmentation.morphological_chan_vese(X0, n_iter, init_level_set="checkerboard",
                                              smoothing=2)
    ls = ls.astype(bool)
    # choose the phase with the higher mean inside the brain as foreground
    if X[ls & brain].mean() < X[~ls & brain].mean():
        ls = ~ls
    # Chan-Vese on whole brain separates WM/GM; re-run inside the bright phase
    sub = np.where(ls & brain, X, X[ls & brain].mean() if (ls & brain).any() else 0)
    ls2 = segmentation.morphological_chan_vese(sub, n_iter, init_level_set="checkerboard",
                                               smoothing=2).astype(bool)
    if (ls2 & ls).any() and (~ls2 & ls).any() and sub[ls2 & ls].mean() < sub[~ls2 & ls].mean():
        ls2 = ~ls2
    return _pick(ndi.binary_fill_holes(ls2 & ls), X, brain)


def watershed_seg(img, skull_stripped=False, brain_mask=None):
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    grad = filters.sobel(X)
    t = filters.threshold_multiotsu(X[brain], classes=3)
    markers = np.zeros(X.shape, int)
    markers[(X < t[0]) & brain] = 1
    markers[(X > t[1]) & brain] = 2
    markers[~brain] = 1
    ws = segmentation.watershed(grad, markers)
    return _pick(ws == 2, X, brain)


def region_growing(img, skull_stripped=False, brain_mask=None, tol=None, tol_k=1.5, sigma=2.0):
    """Flood fill from the brightest Gaussian-smoothed brain pixel.
    tolerance = tol_k * std(X | brain) unless tol is given; defaults reproduce the published runs."""
    X, brain = preprocess(img, skull_stripped, brain_mask=brain_mask)
    sm = filters.gaussian(X, sigma)
    seed = np.unravel_index(np.argmax(np.where(brain, sm, -1)), X.shape)
    tol = tol if tol is not None else tol_k * X[brain].std()
    bw = segmentation.flood(sm, seed, tolerance=tol) & brain
    return ndi.binary_fill_holes(ndi.binary_opening(bw, structure=morphology.disk(2)))


BASELINES = {
    "Otsu+Morph": otsu_morph,
    "K-means": kmeans_seg,
    "FCM": fcm_seg,
    "Chan-Vese": chan_vese_seg,
    "Watershed": watershed_seg,
    "RegionGrow": region_growing,
}
