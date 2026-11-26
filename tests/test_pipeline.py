"""Functional tests on synthetic phantoms (run: python tests/test_pipeline.py)."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment, all_metrics  # noqa: E402
from amcd.datasets import synthetic_phantom  # noqa: E402

warnings.filterwarnings("ignore")


def test_metrics_identity():
    m = np.zeros((32, 32), bool); m[8:20, 8:20] = True
    r = all_metrics(m, m)
    assert abs(r["dice"] - 1) < 1e-9 and r["hd95"] == 0


def test_positive_phantom():
    img, gt = synthetic_phantom(256, seed=4)
    r = amcd_segment(img)
    assert r.detected and all_metrics(r.raw_mask, gt)["dice"] > 0.8


def test_negative_phantom():
    img, _ = synthetic_phantom(256, seed=1, tumour=False)
    assert not amcd_segment(img).detected


def test_ablation_configs_run():
    img, _ = synthetic_phantom(128, seed=2)
    for kw in (dict(adaptive_se=False), dict(reconstruction=False), dict(refine="none"),
               dict(multiscale_gradient=False), dict(use_asymmetry=False)):
        amcd_segment(img, AMCDConfig(**kw))


def test_empty_and_constant_slice():
    z = np.zeros((64, 64), dtype=np.float64)
    r = amcd_segment(z, AMCDConfig(skull_stripped=True))
    assert not r.detected and not r.raw_mask.any()
    c = np.full((64, 64), 0.5, dtype=np.float64)
    r2 = amcd_segment(c, AMCDConfig(skull_stripped=True))
    assert not r2.detected


def test_pattern_spectrum_early_stop():
    from amcd.adaptive_se import pattern_spectrum
    from amcd.preprocess import preprocess
    img, _ = synthetic_phantom(128, seed=0)
    x, brain = preprocess(img)
    thr = np.quantile(x[brain], 0.85)
    bright = np.where(brain & (x >= thr), x, 0.0)
    r1, ps1 = pattern_spectrum(bright, brain, r_max=20, step=2)
    # Force full evaluation without zero-volume early stop via tiny positive floor
    r2, ps2 = pattern_spectrum(np.where(brain, np.maximum(bright, 1e-15), 0.0), brain, r_max=20, step=2)
    assert np.array_equal(r1, r2) and np.allclose(ps1, ps2, atol=1e-12)


def test_v2_candidate_scale_tracks_size():
    """v2 candidate granulometry must increase with lesion size."""
    from scipy.stats import spearmanr
    req, rc = [], []
    for sc in (0.6, 0.8, 1.0, 1.2, 1.5):
        img, gt = synthetic_phantom(256, seed=1, lesion_scale=sc)
        r = amcd_segment(img, AMCDConfig(scale_source="candidate", use_asymmetry=False))
        req.append(np.sqrt(gt.sum() / np.pi)); rc.append(r.r_cand)
    assert spearmanr(req, rc).correlation > 0.6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
