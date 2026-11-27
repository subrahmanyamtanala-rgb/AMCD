#!/usr/bin/env bash
# Sixth-round run: radius grid without CLAHE (18 cells), chosen on calibration
# patients only. About 3-4 h on a 2-core laptop.
#   BRATS=/data/BraTS2021_Training ./run_revision4.sh
# Send back results/brats_ncgrid/ (and out/tables/ if you like).
set -euo pipefail
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite ncgrid --n-negative 0 \
    --methods NONE --jobs "$JOBS" --resume --out results/brats_ncgrid
python scripts/analyse_review3.py
echo "done: send results/brats_ncgrid/"
