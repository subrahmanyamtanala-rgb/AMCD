# AMCD — Adaptive Morphological Contour Detection for brain-tumour segmentation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24560811.svg)](https://doi.org/10.5281/zenodo.24560811) · MIT licence

Code accompanying the manuscript *"Adaptive Morphological Contour Detection of Brain MR Images for Tumor Region Segmentation"*.

AMCD is a training-free pipeline: morphological skull stripping → Perona–Malik diffusion + CLAHE → **image-adaptive structuring-element scale from the pattern spectrum** → alternating sequential filtering by reconstruction → adaptive multi-level Otsu → multi-cue candidate scoring (detection) → **multi-scale morphological gradient** edge map → morphological geodesic active contour → post-processing.

## Install
```bash
pip install -r requirements.txt
```

## Data (not redistributed)
* **Figshare brain-tumour dataset** (Cheng et al., 2015) — 3064 T1c slices, `.mat` v7.3. Put all `*.mat` files under one folder (sub-folders are fine).
* **BraTS 2021 training set** (or later) — one folder per case containing `*_flair.nii.gz` and `*_seg.nii.gz`.

## Reproduce the paper
```bash
# 1) per-slice metrics (AMCD, 5 ablations, 6 baselines)
python scripts/run_experiments.py --dataset figshare --root /data/figshare --out results/figshare
python scripts/run_experiments.py --dataset brats --root /data/BraTS2021_Training --out results/brats --n-negative 1

# 2) LaTeX tables
python scripts/make_tables.py --figshare results/figshare --brats results/brats --tables out/tables

# 3) result figures
python scripts/make_figures.py --results results/figshare --dataset figshare --root /data/figshare --out out/figures
python scripts/make_figures.py --results results/brats --dataset brats --root /data/BraTS2021_Training --out out/figures

# 4) brain-mask diagnostic for failed Figshare slices
python scripts/inspect_brain_masks.py --root /data/figshare --results results/figshare --out results/figshare/brainmask_check
```
Quick check on a few slices first: add `--limit 50`. Full Figshare (3064 slices × 12 methods) takes roughly 1–3 h on an 8-core CPU; use `--no-ablation` or `--methods` to cut it down.

## Smoke test (no data needed)
```bash
python scripts/run_experiments.py --dataset synthetic --n 12 --out results/synthetic
python scripts/illustrate_pipeline.py      # Fig. 2 & 3 (synthetic illustration only)
python tests/test_pipeline.py
```
Synthetic-phantom numbers are a functional check, **not** results to report.

## Notes
* Segmentation metrics use the ungated mask (`raw_mask`); detection is evaluated separately from the candidate score on BraTS tumour/non-tumour slices, with τ calibrated on a 20 % patient-wise split.
* Figshare has no pixel spacing in the files → HD95/ASSD are in pixels. BraTS is 1 mm isotropic → mm.
* Figshare contains axial, coronal and sagittal slices; the hemispheric-asymmetry cue is weak on non-axial views (ablation A5 measures its effect).
* All parameters are in `amcd/segment.py::AMCDConfig`.

## Scale study (current manuscript)
*"How Much Does Morphological Scale Adaptation Help? Training-Free Brain Tumour Segmentation in MR Images"*

Every table and figure of the scale-study manuscript is regenerated from the released per-slice results:
```bash
python scripts/make_scale_paper.py --out-tables out/tables --out-figures out/figures
```
Inputs: `results/brats` (v1 + baselines), `results/brats_grid` (`--suite fixedgrid`), `results/brats_rev2` (`--suite revision2`: r_o 6–20 and oracle radii), plus `results/figshare_grid` and the brain-mask check for the Figshare limitation.
Calibrated configuration: `AMCDConfig(adaptive_se=False, fixed_r_o=8, fixed_r_c=1, use_asymmetry=False)`, chosen on the 20% calibration patients (MD5 hash split).

## Revision experiments (review response)
**One command for everything that needs the images** (resumable; ~6–7 h on a 2-core laptop):
```bash
FIGSHARE=/data/figshare BRATS=/data/BraTS2021_Training ./run_revision.sh
# add validated Figshare brain masks (<slice id>.npy/.png from SynthStrip or HD-BET):
FIGSHARE=... BRATS=... BRAIN_MASK_DIR=/data/figshare_brainmasks ./run_revision.sh
```
It runs the brain-mask diagnostic, the fixed-radius grid (15 cells) with the global and candidate scales on BraTS and on a patient-independent Figshare sample, optionally the validated-mask comparison, and `scripts/make_review_tables.py` (validation-optimised fixed radius vs adaptive scales on held-out test patients, size-stratified).

**Rounds 4–6 (third to fifth reviews):** component ablations, MGAC iteration sweep (with per-slice stabilisation trace), parameter sensitivity, calibrated detection, resolution test (resampled 2 mm / 0.5 mm pixels), region-growing tolerance × smoothing sweep chosen on calibration patients, tumour shape descriptors and small-tumour qualitative figure at (r_o, r_c) = (8, 1), about 6–7 h:
```bash
BRATS=/data/BraTS2021_Training ./run_revision3.sh
```

Results of that run are in `results/brats_{ablate8,iters8,sens8,cal8,rg8,res0.5,res2,shape}/` with the machine description in `results/environment.txt`; `python scripts/analyse_review3.py` regenerates the corresponding tables.

**Round 7 (sixth review): prespecified confirmation of a CLAHE-free pipeline.**

1. `run_revision4.sh` calibrates two CLAHE-free pipelines on BraTS 2021 (full MCD without CLAHE; simplified MCD = reconstruction filter + adaptive multi-Otsu + largest component, no diffusion/CLAHE/active contour), freezes one radius pair per pipeline on the calibration patients only (`scripts/freeze_configs.py`, which drops test rows before computing anything, records a checksum and refuses to overwrite a freeze), and evaluates the frozen choice on BraTS (a contaminated estimate). About 4 h.

```
BRATS=/data/BraTS2021_Training ./run_revision4.sh
```

2. `run_independent.sh` evaluates the frozen configurations, with no tuning, on an independent BraTS-format cohort (e.g. BraTS-Africa, BraTS 2023 file naming is supported), on the reference-selected slice and on a label-free slice chosen by the simplified pipeline's candidate score.

```
COHORT=/data/BraTS-Africa/Training ./run_independent.sh
```

**Round 3** (extended radii r_o 6–20 and oracle per-slice radii on BraTS; Figshare only with validated brain masks):
```bash
BRATS=/data/BraTS2021_Training ./run_revision2.sh
```
Results of round 2 are in `results/brats_grid`, `results/figshare_grid` and `results/figshare/brainmask_check/brainmask_check.csv`.

Individual steps:
```bash
# patient-level statistics, CIs, Holm-corrected ablations, MGAC on localised seeds, BraTS error analysis
python scripts/stats_extended.py --figshare results/figshare --brats results/brats

# ablation matrix: fixed (2,1) and (3,2) radii, no-asymmetry, AMCD v2 (candidate-specific scale) and its ablations
python scripts/run_experiments.py --dataset brats --root /data/BraTS2021_Training --suite review --out results/brats_review
python scripts/run_experiments.py --dataset figshare --root /data/figshare --suite review --per-patient 1 --out results/figshare_review

# same, with brain masks from a validated skull-stripping tool saved as <slice id>.npy / .png
python scripts/run_experiments.py --dataset figshare --root /data/figshare --suite review --per-patient 1 \
       --brain-mask-dir /data/figshare_brainmasks --out results/figshare_review_extmask
```
`AMCDConfig(scale_source="candidate")` enables AMCD v2: the scale is the binary granulometry of the selected candidate, which sets the contour band, gradient scales and iteration budget. On synthetic phantoms it tracks lesion size (Spearman 0.72 vs -0.26 for the global scale); it has **not** yet been evaluated on clinical data.

## Included results
`results/brats/per_slice.csv` (1251 tumour + 1225 tumour-free FLAIR slices) and `results/figshare/per_slice.csv`: the **103-slice systematic sample** (files 1, 31, …, 3061; 86 patients) from the first evaluation, on which the brain-extraction failure was diagnosed (`per_slice_incl_pilot.csv` additionally contains development slices 2 and 3, excluded). `results/figshare_grid/per_slice.csv`: the **233-patient sample** (one slice per patient, `--per-patient 1`) on which all scale configurations were run. Both are reported in the paper only as a documented failure, not as validation hold the per-slice metrics behind the manuscript tables. Only derived metrics are included; the images themselves must be obtained from their providers.

## Citation
See `CITATION.cff`. The manuscript version is release v1.1.0, archived at [10.5281/zenodo.24626177](https://doi.org/10.5281/zenodo.24626177); the badge above is the concept DOI, which resolves to the latest version. Please cite the archived release and the accompanying article once published.

## Reproducibility
* **Data split:** `results/split/brats_split_manifest.csv` lists every BraTS slice (tumour and tumour-free) with its patient and calibration/test assignment (MD5 hash of the patient id; 20% calibration).
* **Cohort:** 1251 patients → 1251 tumour slices (largest-tumour axial slice) and 1225 tumour-free slices (26 cases have no tumour-free axial slice with ≥50% of the maximal brain area). Calibration: 263 + 255; test: 988 + 970.
* **Environment:** `run_revision3.sh` writes `results/environment.txt` (Python, platform, `pip freeze`) on the machine that ran the experiments.
* **Regenerate the manuscript numbers:** `python scripts/make_scale_paper.py --out-tables out/tables --out-figures out/figures` (scale study), `python scripts/analyse_review3.py` (ablations, sensitivity, iterations, resolution, region-growing sweep and calibrated detection once `run_revision3.sh` has been run).
* **Bootstrap CIs** use a seed derived from the per-patient values, so the same result has the same interval in every table.
* **Defaults preserved:** the sensitivity/ablation options added in `AMCDConfig` reproduce the published outputs bit-for-bit at their defaults.

**Radii.** `r_o` is the radius of both the opening and the closing by reconstruction (the ASF). `r_c` is the radius of the binary opening that cleans the thresholded candidate mask; it also sets the initial contour band `d = r_c + 3` and the MGAC iteration budget. It is not a closing radius.
