#!/usr/bin/env bash
# Third-review experiments at the calibrated operating point (r_o, r_c) = (8, 1). Resumable.
#   BRATS=/data/BraTS2021_Training ./run_revision3.sh
# Rough time on a 2-core laptop: ~3 h in total.
set -euo pipefail
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"

echo "== 0/4 record the software environment"
mkdir -p results
{ python --version; python -c "import platform; print(platform.platform()); print(platform.processor())";
  python -m pip freeze; } > results/environment.txt 2>&1

echo "== 1/4 detection with the calibrated configuration (tumour + tumour-free slices)"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite cal8 --methods NONE \
       --n-negative 1 --jobs "$JOBS" --resume --out results/brats_cal8

echo "== 2/4 component ablations at (8,1)"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite ablate8 --methods NONE \
       --n-negative 0 --jobs "$JOBS" --resume --out results/brats_ablate8

echo "== 3/4 parameter sensitivity at (8,1)"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite sens8 --methods NONE \
       --n-negative 0 --jobs "$JOBS" --resume --out results/brats_sens8

echo "== 4/4 tables"
mkdir -p out/tables
python scripts/analyse_review3.py --results results --tables out/tables
echo "done: send results/brats_cal8, results/brats_ablate8, results/brats_sens8, results/environment.txt and out/tables"
