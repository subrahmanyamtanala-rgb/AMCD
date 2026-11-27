#!/usr/bin/env bash
# Seventh-round run (sixth review): calibrate two CLAHE-free pipelines on BraTS 2021,
# freeze them on the calibration patients only, then evaluate the frozen choice.
#   1. grid: full MCD without CLAHE (NC) and simplified MCD (SP), r_o in {4,6,8,10,12,16} x r_c in {1,2,3}
#   2. freeze: scripts/freeze_configs.py reads calibration-patient rows only and writes
#      results/frozen_configs.json (it refuses to overwrite an existing freeze)
#   3. frozen suite on BraTS (reported as a CONTAMINATED test: these patients informed earlier decisions)
#   4. tables and the qualitative figure
# About 4 h on a 2-core laptop.
#   BRATS=/data/BraTS2021_Training ./run_revision4.sh
# Send back results/brats_simp/, results/frozen_configs.json, results/brats_frozen/ and out/.
set -euo pipefail
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"
R="python scripts/run_experiments.py --dataset brats --root $BRATS --methods NONE --jobs $JOBS --resume --n-negative 0"

echo "== 1/4 calibration grid (37 configurations)"
$R --suite simp --out results/brats_simp

echo "== 2/4 freeze on calibration patients only"
if [ -f results/frozen_configs.json ]; then
    echo "results/frozen_configs.json already exists; keeping the existing freeze"
else
    python scripts/freeze_configs.py
fi

echo "== 3/4 frozen configurations on BraTS"
$R --suite frozen --out results/brats_frozen

echo "== 4/4 tables and figure"
python scripts/analyse_frozen.py --results results/brats_frozen --cohort brats --tag brats
python scripts/analyse_review3.py
python scripts/qual_brats.py --root "$BRATS" --results results --out out/figures
echo "done: send results/brats_simp/, results/frozen_configs.json, results/brats_frozen/ and out/"
