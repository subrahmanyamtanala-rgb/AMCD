"""Adaptive Morphological Contour Detection (AMCD) for tumour-region
segmentation in 2-D brain MR slices.

Pipeline (Sec. 3 of the manuscript):
  1. pre-processing (normalise, skull strip, Perona-Malik, CLAHE)
  2. adaptive SE scale r* from the pattern spectrum
  3. alternating opening/closing by reconstruction with radius r_o
  4. adaptive multi-level Otsu thresholding -> candidate regions
  5. multi-cue candidate scoring -> detection decision + seed region
  6. multi-scale morphological gradient -> edge-stopping map g
  7. morphological geodesic active contour refinement
  8. morphological post-processing and contour extraction
Every stage can be switched off through AMCDConfig for ablation.
"""
from dataclasses import dataclass, field, asdict
import time
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation

from .preprocess import preprocess
from .adaptive_se import (_disk, adaptive_radius, derive_radii, candidate_radius,
                          opening_by_reconstruction, closing_by_reconstruction)


@dataclass
class AMCDConfig:
    skull_stripped: bool = False
    diffusion_iter: int = 10
    use_clahe: bool = True
    adaptive_se: bool = True          # False -> fixed radii (ablation A1)
    fixed_r_o: int = 3
    fixed_r_c: int = 2                # candidate-cleaning radius (binary opening of the Otsu mask), sets band d = r_c + 3
    reconstruction: bool = True       # False -> plain opening/closing (A2)
    refine: str = "mgac"              # "mgac" | "none" (A3)
    multiscale_gradient: bool = True  # False -> single 3x3 gradient (A4)
    use_asymmetry: bool = True
    weights: tuple = (0.35, 0.20, 0.15, 0.15, 0.15)  # I, solidity, area, asym, border
    min_area_frac: float = 0.002      # of brain area
    det_threshold: float = 0.70
    smoothing: int = 1
    max_iter: int = 200
    # --- AMCD v2 options (defaults reproduce v1) ---
    scale_source: str = "global"      # "global" (v1: bright-map spectrum) | "candidate" (v2)
    # --- sensitivity / ablation settings (defaults reproduce the published runs) ---
    clahe_clip: float = 0.01          # CLAHE clip limit
    otsu_classes: int = 3             # multi-Otsu classes for the candidate threshold
    otsu_upper_frac: float = 0.30     # switch to classes+1 if the upper class exceeds this brain fraction (>=1 disables)
    scoring: str = "cues"             # "cues" (five-cue score) | "largest" (largest admissible component)
    theta_q: float = 40.0             # MGAC balloon threshold: percentile of g inside the brain
    iter_scale: float = 1.0           # multiplier on the MGAC iteration budget N
    mgac_iters: int = 0               # >0: use exactly this many MGAC iterations (overrides the rule)


@dataclass
class AMCDResult:
    mask: np.ndarray
    detected: bool
    score: float
    contours: list
    r_star: float
    r_o: int
    r_c: int
    runtime_s: float
    stages: dict = field(default_factory=dict)
    raw_mask: np.ndarray = None   # segmentation before the detection gate
    r_cand: float = float("nan")  # v2 candidate-specific scale
    mgac_iters_run: int = 0        # MGAC iterations actually run
    mgac_stable_iter: int = -1     # first iteration after which the level set no longer changes (-1: never)
    mgac_last_change: int = -1     # pixels changed in the last MGAC iteration
    mgac_area: int = -1            # area of the final MGAC level set (pixels)
    otsu_classes: int = 0          # multi-Otsu classes actually used for the candidate threshold


def _multiscale_gradient(J, mask, radii, use_ms=True):
    if not use_ms:
        se3 = np.ones((3, 3), dtype=bool)
        G = morphology.dilation(J, se3) - morphology.erosion(J, se3)
        return np.where(mask, G, 0.0)
    radii = sorted(set(int(max(1, r)) for r in radii))
    w = np.array([1.0 / (k + 1) for k in range(len(radii))])
    w = w / w.sum()
    G = np.zeros_like(J)
    for wk, r in zip(w, radii):
        se = _disk(r)
        # normalise by r so that wider SEs do not dominate by amplitude alone
        G += wk * (morphology.dilation(J, se) - morphology.erosion(J, se)) / r
    G = G / max(G[mask].max() if mask.any() else G.max(), 1e-8)
    return np.where(mask, G, 0.0)


def _edge_stopping(G, mask):
    lam = np.median(G[mask]) + 1e-6 if mask.any() else 0.05
    g = 1.0 / (1.0 + (G / lam) ** 2)
    return np.where(mask, g, 0.0)


def _candidate_threshold_k(J, mask, classes=3, upper_frac=0.30):
    """Upper multi-Otsu threshold on J inside the mask, and the number of classes used.
    Rule: K = `classes` (3); if the share of mask pixels above the top threshold exceeds
    `upper_frac` (0.30), K = classes + 1 and its top threshold is used. Falls back to the
    two-class Otsu threshold if the histogram has too few distinct values."""
    vals = J[mask]
    if vals.size == 0 or np.allclose(vals, vals[0]):
        return (float(vals[0]) if vals.size else 0.0), 1
    k = classes
    try:
        t = filters.threshold_multiotsu(vals, classes=classes)[-1]
        if (vals > t).mean() > upper_frac:  # upper class too large -> one more class
            t = filters.threshold_multiotsu(vals, classes=classes + 1)[-1]
            k = classes + 1
    except ValueError:
        t, k = filters.threshold_otsu(vals), 2
    return float(t), k


def _candidate_threshold(J, mask, classes=3, upper_frac=0.30):
    return _candidate_threshold_k(J, mask, classes, upper_frac)[0]


def _score_regions(J, cand, brain, cfg):
    lab = measure.label(cand)
    props = measure.regionprops(lab, intensity_image=J)
    if not props:
        return None, 0.0, lab, []
    mu, sd = J[brain].mean(), J[brain].std() + 1e-6
    brain_area = brain.sum()
    a0 = cfg.min_area_frac * brain_area * 5
    rim = brain & ~ndi.binary_erosion(brain, iterations=max(2, int(max(J.shape) / 64)))
    cols = np.where(brain.any(0))[0]
    cx = 0.5 * (cols.min() + cols.max()) if cols.size else J.shape[1] / 2
    mirror = np.zeros_like(J)
    xs = np.arange(J.shape[1])
    xm = np.clip(np.round(2 * cx - xs).astype(int), 0, J.shape[1] - 1)
    mirror[:, :] = J[:, xm]
    wI, wS, wA, wAs, wB = cfg.weights
    if not cfg.use_asymmetry:
        wAs = 0.0
    wsum = wI + wS + wA + wAs + wB
    scored = []
    for p in props:
        if p.area < cfg.min_area_frac * brain_area:
            continue
        reg = lab == p.label
        sI = np.clip((p.mean_intensity - mu) / (3 * sd), 0, 1)
        sS = p.solidity
        sA = 1.0 - np.exp(-p.area / max(a0, 1.0))
        sAs = np.clip((p.mean_intensity - mirror[reg].mean()) / (3 * sd), 0, 1)
        sB = 1.0 - (reg & rim).sum() / p.area
        s = (wI * sI + wS * sS + wA * sA + wAs * sAs + wB * sB) / wsum
        scored.append((s, p.label, dict(I=sI, sol=sS, area=sA, asym=sAs, border=sB)))
    if not scored:
        return None, 0.0, lab, []
    scored.sort(key=lambda t: -t[0])
    return scored[0][1], float(scored[0][0]), lab, scored


def amcd_segment(img, cfg: AMCDConfig = None, keep_stages=False, brain_mask=None):
    cfg = cfg or AMCDConfig()
    t0 = time.perf_counter()
    h = max(img.shape)
    X, brain = preprocess(img, cfg.skull_stripped, cfg.diffusion_iter, cfg.use_clahe,
                          brain_mask=brain_mask, clahe_clip=cfg.clahe_clip)
    if not brain.any():
        res_mask = np.zeros_like(brain)
        return AMCDResult(res_mask, False, 0.0, [], float("nan"), 0, 0,
                          time.perf_counter() - t0, {}, raw_mask=res_mask)

    # --- 2. adaptive structuring-element scale
    if cfg.adaptive_se:
        r_star, radii, ps = adaptive_radius(X, brain)
        r_o, r_c = derive_radii(r_star, h)
    else:
        r_star, radii, ps = float("nan"), None, None
        r_o, r_c = cfg.fixed_r_o, cfg.fixed_r_c

    # --- 3. alternating sequential filter (by reconstruction)
    if cfg.reconstruction:
        J = closing_by_reconstruction(opening_by_reconstruction(X, r_o), r_o)
    else:
        se_o = _disk(r_o)
        J = morphology.closing(morphology.opening(X, se_o), se_o)
    J = np.where(brain, J, 0.0)

    # --- 4. adaptive thresholding
    t, k_otsu = _candidate_threshold_k(J, brain, cfg.otsu_classes, cfg.otsu_upper_frac)
    cand = (J > t) & brain
    cand = ndi.binary_opening(cand, structure=morphology.disk(max(1, r_c)))
    cand = ndi.binary_fill_holes(cand)

    # --- 5. scoring / detection
    best, score, lab, scored = _score_regions(J, cand, brain, cfg)
    if cfg.scoring == "largest" and scored:
        # ablation: ignore the cue ranking and take the largest admissible component
        areas = {lb: int((lab == lb).sum()) for _, lb, _ in scored}
        best = max(areas, key=areas.get)
        score = float(next(sc for sc, lb, _ in scored if lb == best))
    detected = best is not None and score >= cfg.det_threshold
    stages = {}
    if keep_stages:
        stages.update(pre=X, brain=brain, asf=J, cand=cand, radii=radii, ps=ps, thr=t)
    if best is None:
        res_mask = np.zeros_like(brain)
        return AMCDResult(res_mask, False, 0.0, [], r_star, r_o, r_c,
                          time.perf_counter() - t0, stages, raw_mask=res_mask)
    seed = lab == best

    # --- 6-7. contour refinement
    r_cand = float("nan")
    if cfg.scale_source == "candidate":
        # v2: scale of the selected lesion itself sets the refinement geometry
        r_cand, _, _ = candidate_radius(seed)
        rc = max(1.0, r_cand)
        grad_radii = [1, max(1, int(round(rc / 4))), max(1, int(round(rc / 2)))]
        d = int(np.clip(round(rc / 3), r_c + 3, max(r_c + 3, h // 16)))
    else:
        grad_radii = [1, max(1, r_o // 2), r_o]
        d = r_c + 3
    if cfg.refine == "mgac":
        G = _multiscale_gradient(J, brain, grad_radii, cfg.multiscale_gradient)
        g = _edge_stopping(G, brain)
        init = ndi.binary_dilation(seed, structure=morphology.disk(d)) & brain
        # published rule N = clip(4d + 20, 20, max_iter); iter_scale rescales both N and its bounds
        n_iter = int(np.clip(round(cfg.iter_scale * (4 * d + 20)),
                             round(cfg.iter_scale * 20), round(cfg.iter_scale * cfg.max_iter)))
        if cfg.mgac_iters > 0:
            n_iter = int(cfg.mgac_iters)
        thr_g = float(np.percentile(g[brain], cfg.theta_q))
        trace = {"prev": None, "changes": []}

        def _cb(u):  # records only; does not alter the evolution
            if trace["prev"] is not None:
                trace["changes"].append(int((u != trace["prev"]).sum()))
            trace["prev"] = u.copy()
        ls = segmentation.morphological_geodesic_active_contour(
            g, n_iter, init_level_set=init.astype(np.int8),
            smoothing=cfg.smoothing, threshold=thr_g, balloon=-1, iter_callback=_cb)
        ch = trace["changes"]
        mgac_stats = dict(mgac_iters_run=len(ch), mgac_last_change=ch[-1] if ch else 0,
                          mgac_area=int(ls.sum()))
        nz = [i for i, c in enumerate(ch) if c > 0]
        mgac_stats["mgac_stable_iter"] = (nz[-1] + 1 if nz else 0) if (not ch or ch[-1] == 0) else -1
        ref = ls.astype(bool)
        # region constraint: local Otsu threshold inside the initial band
        band = init | ref
        try:
            t_loc = filters.threshold_otsu(J[band])
        except ValueError:
            t_loc = t
        t_mid = max(t_loc, 0.5 * (t + float(J[brain].mean())))
        ref = (ref & (J > t_mid)) | seed
        if keep_stages:
            stages.update(G=G, g=g, init=init, refined_raw=ls.astype(bool))
    else:
        ref = seed
        mgac_stats = {}

    # --- 8. post-processing
    ref = ndi.binary_fill_holes(ref)
    ref = ndi.binary_opening(ref, structure=morphology.disk(1))
    lab2 = measure.label(ref)
    if lab2.max() > 0:
        ov = [((lab2 == k) & seed).sum() for k in range(1, lab2.max() + 1)]
        ref = lab2 == (int(np.argmax(ov)) + 1)
    ref &= brain
    if not detected:
        final = np.zeros_like(ref)
    else:
        final = ref
    contours = measure.find_contours(final.astype(float), 0.5) if final.any() else []
    if keep_stages:
        stages.update(seed=seed, final_before_det=ref, scored=scored)
    if keep_stages:
        stages.update(grad_radii=grad_radii, band=d)
    return AMCDResult(final, bool(detected), score, contours, r_star, r_o, r_c,
                      time.perf_counter() - t0, stages, raw_mask=ref, r_cand=r_cand, otsu_classes=k_otsu, **mgac_stats)


def config_dict(cfg):
    return asdict(cfg)
