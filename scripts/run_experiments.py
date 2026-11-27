#!/usr/bin/env python3
"""Run AMCD, its ablations and the classical baselines on a dataset and
write per-slice metrics to <out>/per_slice.csv.

Examples
--------
python scripts/run_experiments.py --dataset figshare --root /data/figshare --out results/figshare
python scripts/run_experiments.py --dataset brats --root /data/BraTS2021_Training --out results/brats --n-negative 1
python scripts/run_experiments.py --dataset synthetic --n 20 --out results/synthetic   # smoke test only
"""
import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from amcd import AMCDConfig, amcd_segment, all_metrics, BASELINES  # noqa: E402
from amcd.datasets import iter_figshare, iter_brats, synthetic_phantom  # noqa: E402
from amcd.adaptive_se import derive_radii  # noqa: E402

warnings.filterwarnings("ignore")

ABLATIONS = {
    "AMCD": {},
    "A1-fixedSE": dict(adaptive_se=False),
    "A2-noRecon": dict(reconstruction=False),
    "A3-noRefine": dict(refine="none"),
    "A4-singleGrad": dict(multiscale_gradient=False),
    "A5-noAsym": dict(use_asymmetry=False),
}

# Review-response ablation matrix (--suite review). Isolates (i) per-slice
# adaptation vs. simply smaller radii, (ii) the asymmetry cue, and (iii) the
# v2 candidate-specific scale, each with and without MGAC / reconstruction.
REVIEW = {
    "AMCD": {},                                                    # v1 as published
    "F11": dict(adaptive_se=False, fixed_r_o=1, fixed_r_c=1),
    "F21": dict(adaptive_se=False, fixed_r_o=2, fixed_r_c=1),      # fixed radii = v1 modal values
    "F32": dict(adaptive_se=False, fixed_r_o=3, fixed_r_c=2),      # = A1
    "v1-noAsym": dict(use_asymmetry=False),                        # = A5
    "F21-noAsym": dict(adaptive_se=False, fixed_r_o=2, fixed_r_c=1, use_asymmetry=False),
    "v2": dict(scale_source="candidate", use_asymmetry=False),
    "v2-asym": dict(scale_source="candidate"),
    "v2-noMGAC": dict(scale_source="candidate", use_asymmetry=False, refine="none"),
    "v2-noRecon": dict(scale_source="candidate", use_asymmetry=False, reconstruction=False),
    "v2-singleGrad": dict(scale_source="candidate", use_asymmetry=False, multiscale_gradient=False),
}


# Fixed-radius grid (--suite fixedgrid), orientation-independent scoring (no
# asymmetry cue). The best cell is chosen on calibration patients only by
# scripts/make_review_tables.py and compared with the adaptive scales on the
# held-out test patients.
FIXED_GRID = {f"G{ro}{rc}": dict(adaptive_se=False, fixed_r_o=ro, fixed_r_c=rc, use_asymmetry=False)
              for ro in (1, 2, 3, 4, 6) for rc in (1, 2, 3)}
FIXED_GRID["v1-noAsym"] = dict(use_asymmetry=False)
FIXED_GRID["v2"] = dict(scale_source="candidate", use_asymmetry=False)


# Extended grid (--suite scale2): larger fixed radii, because BraTS Dice was
# still rising at r_o = 6, plus ORACLE per-slice radii r_o = round(alpha * R_eq)
# from the reference tumour (upper bound on what any per-slice adaptive scale
# could achieve; uses ground truth, so it is a diagnostic, never a method).
SCALE2 = {f"G{ro}{rc}": dict(adaptive_se=False, fixed_r_o=ro, fixed_r_c=rc, use_asymmetry=False)
          for ro in (6, 8, 10, 12, 16, 20) for rc in (1, 2)}
for _a in (0.15, 0.25, 0.35, 0.5):
    SCALE2[f"ORACLE{int(_a * 100):02d}"] = dict(adaptive_se=False, fixed_r_c=1, use_asymmetry=False,
                                                 oracle_alpha=_a)


# Revision-2 suite (--suite revision2), used for the published scale study:
# fixed r_o = 6..20 with r_c = 1, plus three oracle rules from each slice's
# ground-truth equivalent radius r_eq = sqrt(|GT| / pi) (added in process()).
REVISION2_RADII = (6, 8, 10, 12, 14, 16, 18, 20)
REVISION2 = {f"R{ro:02d}": dict(adaptive_se=False, fixed_r_o=ro, fixed_r_c=1, use_asymmetry=False)
             for ro in REVISION2_RADII}


# Third review: component ablations (--suite ablate8) and parameter sensitivity
# (--suite sens8) at the calibrated operating point (r_o, r_c) = (8, 1), plus
# the calibrated configuration alone (--suite cal8) for detection with negatives.
_CAL8 = dict(adaptive_se=False, fixed_r_o=8, fixed_r_c=1, use_asymmetry=False)
CAL8 = {"CAL8": dict(_CAL8)}
ABLATE8 = {
    "CAL8": dict(_CAL8),
    "CAL8-noRecon": dict(_CAL8, reconstruction=False),
    "CAL8-noMGAC": dict(_CAL8, refine="none"),
    "CAL8-singleGrad": dict(_CAL8, multiscale_gradient=False),
    "CAL8-noCLAHE": dict(_CAL8, use_clahe=False),
    "CAL8-noDiffusion": dict(_CAL8, diffusion_iter=0),
    "CAL8-largestComp": dict(_CAL8, scoring="largest"),
    "CAL8-rc2": dict(_CAL8, fixed_r_c=2),
    "CAL8-rc3": dict(_CAL8, fixed_r_c=3),
}
SENS8 = {
    "CAL8": dict(_CAL8),
    "S-clahe0.005": dict(_CAL8, clahe_clip=0.005),
    "S-clahe0.02": dict(_CAL8, clahe_clip=0.02),
    "S-clahe0.03": dict(_CAL8, clahe_clip=0.03),
    "S-otsu3fixed": dict(_CAL8, otsu_upper_frac=1.01),
    "S-otsu4fixed": dict(_CAL8, otsu_classes=4, otsu_upper_frac=1.01),
    "S-minarea0.001": dict(_CAL8, min_area_frac=0.001),
    "S-minarea0.004": dict(_CAL8, min_area_frac=0.004),
    "S-theta30": dict(_CAL8, theta_q=30.0),
    "S-theta50": dict(_CAL8, theta_q=50.0),
    "S-iter0.5": dict(_CAL8, iter_scale=0.5),
    "S-iter2": dict(_CAL8, iter_scale=2.0),
    "S-wEqual": dict(_CAL8, weights=(0.25, 0.25, 0.25, 0.0, 0.25)),
    "S-wContrast": dict(_CAL8, weights=(1.0, 0.0, 0.0, 0.0, 0.0)),
}


# Fourth review: MGAC iteration sweep at (8,1) (published rule gives N = 36 there)
ITERS8 = {f"CAL8-N{n:03d}": dict(_CAL8, mgac_iters=n) for n in (20, 40, 60, 80, 100, 150)}
ITERS8["CAL8"] = dict(_CAL8)
# Resolution test (--suite res8 with --resample f): radius 8 px vs radius round(8 mm / spacing)
def _res8(f):
    return {"CAL8-px": dict(_CAL8),
            "CAL8-mm": dict(_CAL8, fixed_r_o=max(1, int(round(8 * f)))),
            "CAL8-mm-rc": dict(_CAL8, fixed_r_o=max(1, int(round(8 * f))), fixed_r_c=max(1, int(round(1 * f))))}


# Fifth review: region-growing sensitivity (--suite rg8): tolerance k * std(X|B) and
# smoothing sigma; the setting is chosen on calibration patients in analyse_review3.py.
RG_TOL = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
RG_SIGMA = (1.0, 2.0, 3.0)
RG8 = {"CAL8": dict(_CAL8)}

# After the ablations (sixth round): CLAHE lowered Dice at (8,1) on both calibration and
# test patients. Radius grid without CLAHE (--suite ncgrid). Selection rule fixed before
# the run (scripts/analyse_review3.py): highest mean Dice on the calibration patients;
# ties to the smaller r_o, then the smaller r_c.
NCGRID = {"CAL8": dict(_CAL8)}
NCGRID.update({f"NC{ro:02d}{rc}": dict(_CAL8, fixed_r_o=ro, fixed_r_c=rc, use_clahe=False)
               for ro in (4, 6, 8, 10, 12, 16) for rc in (1, 2, 3)})

# Seventh round (sixth review): calibration grid for two CLAHE-free pipelines (--suite simp).
#   NC: full MCD without CLAHE.
#   SP: simplified MCD = normalisation + filtering by reconstruction + adaptive multi-Otsu
#       + binary opening + largest admissible component + post-processing
#       (no diffusion, no CLAHE, no gradient/MGAC, no cue score).
# scripts/freeze_configs.py chooses one cell per pipeline on the CALIBRATION patients
# only and writes results/frozen_configs.json; --suite frozen then evaluates exactly
# those configurations on any cohort (BraTS test patients, or an independent cohort).
SIMPLE = dict(use_clahe=False, diffusion_iter=0, refine="none", scoring="largest")
SIMP = {"CAL8": dict(_CAL8)}
SIMP.update(NCGRID)
SIMP.update({f"SP{ro:02d}{rc}": dict(_CAL8, fixed_r_o=ro, fixed_r_c=rc, **SIMPLE)
             for ro in (4, 6, 8, 10, 12, 16) for rc in (1, 2, 3)})


def _frozen_suite(path):
    """Configurations frozen by scripts/freeze_configs.py, plus the reported MCD and
    Otsu-rule variants of the simplified pipeline at its frozen radius."""
    import json
    fz = json.load(open(path))
    out = {"MCD-reported": dict(_CAL8)}
    for key in ("MCD-noCLAHE", "SMCD"):
        out[key] = dict(fz[key]["config"])
    sp = dict(fz["SMCD"]["config"])
    out["SMCD-otsu3"] = dict(sp, otsu_upper_frac=1.01)  # never switches: always 3 classes
    out["SMCD-otsu4"] = dict(sp, otsu_classes=4, otsu_upper_frac=1.01)  # always 4 classes
    return out


FROZEN_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "frozen_configs.json")


def _per_patient(make_iter, k, seed=0):
    """Patient-independent sample: k slices per patient (fixed seed).
    Two passes so that only slice ids, not images, are held in memory."""
    from collections import defaultdict
    by = defaultdict(list)
    for smp in make_iter():
        by[smp["patient"]].append(smp["id"])
    rng = np.random.default_rng(seed)
    keep = set()
    for p in sorted(by):
        lst = by[p]
        keep.update(lst[i] for i in rng.choice(len(lst), size=min(k, len(lst)), replace=False))
    for smp in make_iter():
        if smp["id"] in keep:
            yield smp


def _attach_brain_mask(it, mask_dir):
    """Attach external brain masks saved as <slice id stem>.npy or .png."""
    for s in it:
        stem = os.path.splitext(s["id"])[0]
        for ext in (".npy", ".png"):
            f = os.path.join(mask_dir, stem + ext)
            if os.path.exists(f):
                if ext == ".npy":
                    s["brain_mask"] = np.load(f).astype(bool)
                else:
                    from skimage import io
                    s["brain_mask"] = io.imread(f) > 0
                break
        else:
            print(f"[warn] no external brain mask for {s['id']}; using morphological stripping", file=sys.stderr)
        yield s


def samples(args):
    it = _samples_raw(args)
    if args.per_patient:
        it = _per_patient(lambda: _samples_raw(args), args.per_patient)
    if args.brain_mask_dir:
        it = _attach_brain_mask(it, args.brain_mask_dir)
    yield from it


def _samples_raw(args):
    for smp in _samples_src(args):
        smp["frozen_path"] = args.frozen
        yield smp


def _samples_src(args):
    if args.dataset == "figshare":
        yield from iter_figshare(args.root)
    elif args.dataset == "brats":
        for smp in iter_brats(args.root, modality=args.modality, slices=args.slices,
                              n_negative=args.n_negative, resample=args.resample):
            smp["resample"] = args.resample
            yield smp
    else:
        for s in range(args.n):
            img, gt = synthetic_phantom(256, seed=s, tumour=(s % 4 != 3))
            yield dict(id=f"syn{s:03d}", image=img, mask=gt, label="synthetic",
                       patient=f"syn{s:03d}", spacing=(1.0, 1.0),
                       skull_stripped=False, has_tumour=bool(gt.any()))


def _contrast(img, gt):
    """Tumour-to-brain contrast of the raw slice: (mean in tumour - mean in rest of brain)
    / std in brain, on the non-zero (skull-stripped) support. NaN without a tumour."""
    brain = img > 0
    if not gt.any() or not (brain & ~gt).any():
        return np.nan
    v = img[brain].astype(float)
    return float((img[gt & brain].mean() - img[brain & ~gt].mean()) / (v.std() + 1e-8))


def process(sample, methods, ablation, suite="v1"):
    rows = []
    sk = sample["skull_stripped"]
    gt = sample["mask"]
    base = dict(id=sample["id"], label=sample["label"], patient=sample["patient"],
                has_tumour=int(sample["has_tumour"]), gt_area=int(gt.sum()))
    table = {"review": REVIEW, "fixedgrid": FIXED_GRID, "scale2": SCALE2,
             "revision2": REVISION2, "ablate8": ABLATE8, "sens8": SENS8,
             "cal8": CAL8, "iters8": ITERS8, "rg8": RG8, "ncgrid": NCGRID, "simp": SIMP,
             "res8": _res8(sample.get("resample", 1.0))}.get(suite, ABLATIONS)
    if suite == "frozen":
        table = _frozen_suite(sample.get("frozen_path", FROZEN_PATH))
    names = list(table) if ablation else ["AMCD"]
    bm = sample.get("brain_mask")
    for name in names:
        kw = dict(table[name])
        alpha = kw.pop("oracle_alpha", None)
        if alpha is not None:  # oracle radius from the reference tumour size
            kw["fixed_r_o"] = max(1, int(round(alpha * np.sqrt(max(gt.sum(), 1) / np.pi))))
        cfg = AMCDConfig(skull_stripped=sk, **kw)
        r = amcd_segment(sample["image"], cfg, brain_mask=bm)
        m = all_metrics(r.raw_mask, gt, sample["spacing"])
        rows.append(dict(base, method=name, score=r.score, detected=int(r.detected),
                         r_star=r.r_star, r_o=r.r_o, r_c=r.r_c, r_cand=r.r_cand,
                         runtime=r.runtime_s, **m,
                         **({"mgac_iters_run": r.mgac_iters_run, "mgac_stable_iter": r.mgac_stable_iter,
                             "mgac_last_change": r.mgac_last_change, "mgac_area": r.mgac_area} if suite == "iters8" else {}),
                         **(dict(otsu_classes=r.otsu_classes, pred_area=int(r.raw_mask.sum()),
                                 slice_index=sample.get("slice_index", -1), case_max_slice=sample.get("case_max_slice", -1),
                                 gt_contrast=_contrast(sample["image"], gt)) if suite in ("frozen", "simp") else {})))
    if suite == "frozen":  # baselines under the same protocol
        from amcd.baselines import region_growing
        for name, k, sg in (("RG-default", 1.5, 2.0), ("RG-calibrated", 2.0, 2.0)):
            t0 = time.perf_counter()
            pred = region_growing(sample["image"], skull_stripped=sk, brain_mask=bm, tol_k=k, sigma=sg)
            m = all_metrics(pred, gt, sample["spacing"])
            rows.append(dict(base, method=name, score=np.nan, detected=int(pred.any()), r_star=np.nan, r_o=np.nan,
                             r_c=np.nan, r_cand=np.nan, runtime=time.perf_counter() - t0, **m,
                             otsu_classes=-1, pred_area=int(pred.sum()), slice_index=sample.get("slice_index", -1),
                             case_max_slice=sample.get("case_max_slice", -1), gt_contrast=_contrast(sample["image"], gt)))
    if suite == "rg8" and gt.any():
        from amcd.baselines import region_growing
        for sg in RG_SIGMA:
            for k in RG_TOL:
                t0 = time.perf_counter()
                pred = region_growing(sample["image"], skull_stripped=sk, brain_mask=bm, tol_k=k, sigma=sg)
                m = all_metrics(pred, gt, sample["spacing"])
                rows.append(dict(base, method=f"RG-k{k:.2f}-s{sg:.0f}", score=np.nan, detected=int(pred.any()),
                                 r_star=np.nan, r_o=np.nan, r_c=np.nan, r_cand=np.nan,
                                 runtime=time.perf_counter() - t0, **m))
    if suite == "revision2" and ablation and gt.any():
        h = max(sample["image"].shape)
        r_eq = float(np.sqrt(gt.sum() / np.pi))
        ro_drv, rc_drv = derive_radii(r_eq, h)
        oracle_cfgs = {
            "Oracle-derive": dict(adaptive_se=False, fixed_r_o=ro_drv, fixed_r_c=rc_drv, use_asymmetry=False),
            "Oracle-half": dict(adaptive_se=False, fixed_r_o=max(2, int(round(0.5 * r_eq))), fixed_r_c=1, use_asymmetry=False),
            "Oracle-quarter": dict(adaptive_se=False, fixed_r_o=max(2, int(round(0.25 * r_eq))), fixed_r_c=1, use_asymmetry=False),
        }
        for name, kw in oracle_cfgs.items():
            r = amcd_segment(sample["image"], AMCDConfig(skull_stripped=sk, **kw), brain_mask=bm)
            m = all_metrics(r.raw_mask, gt, sample["spacing"])
            rows.append(dict(base, method=name, score=r.score, detected=int(r.detected),
                             r_star=r_eq, r_o=r.r_o, r_c=r.r_c, r_cand=r.r_cand,
                             runtime=r.runtime_s, **m))
    for name, fn in BASELINES.items():
        if methods and name not in methods:
            continue
        t0 = time.perf_counter()
        try:
            pred = fn(sample["image"], skull_stripped=sk, brain_mask=bm)
        except Exception as e:  # keep the run going; record failure
            print(f"[warn] {name} failed on {sample['id']}: {e}", file=sys.stderr)
            pred = np.zeros_like(gt)
        dt = time.perf_counter() - t0
        m = all_metrics(pred, gt, sample["spacing"])
        rows.append(dict(base, method=name, score=np.nan, detected=int(pred.any()),
                         r_star=np.nan, r_o=np.nan, r_c=np.nan, r_cand=np.nan,
                         runtime=dt, **m))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["figshare", "brats", "synthetic"], required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modality", default="flair")
    ap.add_argument("--slices", default="max", choices=["max", "all", "brain"],
                    help="brain: every slice with >= half the maximal brain area (label-free slice selection)")
    ap.add_argument("--frozen", default=FROZEN_PATH, help="frozen configurations for --suite frozen")
    ap.add_argument("--n-negative", type=int, default=1)
    ap.add_argument("--n", type=int, default=20, help="synthetic only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="take every k-th slice (e.g. for stratified pilots)")
    ap.add_argument("--methods", nargs="*", default=None, help="subset of baselines")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--resume", action="store_true", help="append and skip already-processed slice IDs")
    ap.add_argument("--suite", choices=["v1", "review", "fixedgrid", "scale2", "revision2", "ablate8", "sens8", "cal8", "iters8", "res8", "rg8", "ncgrid", "simp", "frozen"], default="v1",
                    help="v1: ablations A1-A5; review: F11/F21/F32/v2 matrix; fixedgrid: 15 fixed radii + v1/v2 (no asymmetry); scale2: r_o 6-20 + oracle per-slice radii")
    ap.add_argument("--resample", type=float, default=1.0,
                    help="BraTS only: resample slices by this factor (2 -> 0.5 mm, 0.5 -> 2 mm pixels)")
    ap.add_argument("--per-patient", type=int, default=0,
                    help="patient-independent sample: k slices per patient")
    ap.add_argument("--brain-mask-dir", default="",
                    help="folder of external brain masks <id>.npy/.png (e.g. from SynthStrip/HD-BET)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "per_slice.csv")
    done_ids = set()
    existing_fields = None
    if args.resume and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", newline="") as rfh:
            rd = csv.DictReader(rfh)
            existing_fields = rd.fieldnames
            for row in rd:
                done_ids.add(row["id"])
        fh = open(path, "a", newline="")
        writer = csv.DictWriter(fh, fieldnames=existing_fields, extrasaction="ignore") if existing_fields else None
    else:
        fh = open(path, "w", newline="")
        writer = None
    n = 0
    t0 = time.time()
    max_pending = max(4, 2 * args.jobs)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        pending = set()
        submitted = 0
        for k, s in enumerate(samples(args)):
            if args.stride > 1 and (k % args.stride) != 0:
                continue
            if args.limit and submitted >= args.limit:
                break
            submitted += 1
            if s["id"] in done_ids:
                continue
            pending.add(ex.submit(process, s, args.methods, not args.no_ablation, args.suite))
            if len(pending) >= max_pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    for row in f.result():
                        if writer is None:
                            writer = csv.DictWriter(fh, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    fh.flush()
                    n += 1
                    if n % 50 == 0:
                        print(f"{n} slices done ({time.time() - t0:.0f} s)", flush=True)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                for row in f.result():
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                fh.flush()
                n += 1
                if n % 50 == 0:
                    print(f"{n} slices done ({time.time() - t0:.0f} s)", flush=True)
    fh.close()
    print(f"wrote {path} ({n} new slices, {len(done_ids)} skipped, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
