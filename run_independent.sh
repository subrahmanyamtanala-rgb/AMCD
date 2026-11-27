#!/usr/bin/env bash
# Independent-cohort evaluation of the FROZEN configurations (run after run_revision4.sh).
# Nothing is tuned on this cohort. Intended for BraTS-Africa (adult glioma, Sub-Saharan
# Africa; BraTS 2023 file naming <case>-t2f.nii.gz / <case>-seg.nii.gz), but any
# skull-stripped BraTS-format FLAIR cohort with labels works.
# Every axial slice with >= half of the maximal brain area is processed, so the same run
# gives (a) the reference-selected largest-tumour slice and (b) a label-free slice choice
# (the slice with the highest simplified-MCD candidate score).
#   COHORT=/data/BraTS-Africa/Training ./run_independent.sh
# Send back results/indep_frozen/ and out/tables/{tab_frozen_indep*.tex,frozen_indep.json}.
set -euo pipefail
: "${COHORT:?set COHORT to the independent cohort folder (one sub-folder per case)}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"
test -f results/frozen_configs.json || { echo "run run_revision4.sh first (no frozen configuration)"; exit 1; }
sha256sum results/frozen_configs.json > results/indep_frozen_configs.sha256 2>/dev/null || shasum -a 256 results/frozen_configs.json > results/indep_frozen_configs.sha256
python scripts/run_experiments.py --dataset brats --root "$COHORT" --suite frozen --slices brain --n-negative 0 \
    --methods NONE --jobs "$JOBS" --resume --out results/indep_frozen
python scripts/analyse_frozen.py --results results/indep_frozen --cohort independent --tag indep
echo "done: send results/indep_frozen/ and out/tables/"
