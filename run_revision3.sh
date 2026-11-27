#!/usr/bin/env bash
# Third/fourth/fifth-review experiments at the calibrated operating point (r_o, r_c) = (8, 1). Resumable.
#   BRATS=/data/BraTS2021_Training ./run_revision3.sh
# Rough time on a 2-core laptop: ~6-7 h in total (steps can be run separately; each resumes).
set -euo pipefail
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"
R="python scripts/run_experiments.py --dataset brats --root $BRATS --methods NONE --jobs $JOBS --resume"

echo "== 0/9 record the software environment"
mkdir -p results
{ python --version; python -c "import platform; print(platform.platform()); print(platform.processor())";
  python -m pip freeze; } > results/environment.txt 2>&1

echo "== 1/9 tumour shape descriptors (reference masks only, minutes)"
python scripts/gt_shape_descriptors.py --root "$BRATS" --out results/brats_shape

echo "== 2/9 component ablations at (8,1)"
$R --suite ablate8 --n-negative 0 --out results/brats_ablate8

echo "== 3/9 MGAC iteration sweep N = 20..150 at (8,1)"
$R --suite iters8 --n-negative 0 --out results/brats_iters8

echo "== 4/9 parameter sensitivity at (8,1)"
$R --suite sens8 --n-negative 0 --out results/brats_sens8

echo "== 5/9 detection with the calibrated configuration (tumour + tumour-free slices)"
$R --suite cal8 --n-negative 1 --out results/brats_cal8

echo "== 6/9 resolution test: 2 mm and 0.5 mm pixels (resampled slices)"
$R --suite res8 --n-negative 0 --resample 0.5 --out results/brats_res0.5
$R --suite res8 --n-negative 0 --resample 2 --out results/brats_res2

echo "== 7/9 region-growing tolerance x smoothing sweep (24 settings, chosen on calibration patients)"
$R --suite rg8 --n-negative 0 --out results/brats_rg8

echo "== 8/9 small-tumour qualitative figure"
mkdir -p out/figures
python scripts/qual_small.py --root "$BRATS" --results results --out out/figures

echo "== 9/9 tables"
mkdir -p out/tables
python scripts/analyse_review3.py --results results --tables out/tables
echo "done: send results/ (brats_shape, brats_ablate8, brats_iters8, brats_sens8, brats_cal8, brats_res0.5, brats_res2, brats_rg8, environment.txt) and out/"
