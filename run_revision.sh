#!/usr/bin/env bash
# Runs every experiment requested in the second review that needs the image data.
# Resumable: re-run the same command after an interruption.
#
#   FIGSHARE=/data/figshare BRATS=/data/BraTS2021_Training ./run_revision.sh
#   # optional: validated brain masks for Figshare (<slice id>.npy or .png, e.g. from SynthStrip/HD-BET)
#   FIGSHARE=... BRATS=... BRAIN_MASK_DIR=/data/figshare_brainmasks ./run_revision.sh
#
# Rough time on a 2-core laptop: BraTS grid ~3 h, Figshare grid ~3-4 h, each external-mask run ~3-4 h.
set -euo pipefail
: "${FIGSHARE:?set FIGSHARE to the Figshare .mat folder}"
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"

echo "== 1/5 brain-mask diagnostic on the failed Figshare slices"
python scripts/inspect_brain_masks.py --root "$FIGSHARE" --results results/figshare \
       --out results/figshare/brainmask_check

echo "== 2/5 fixed-radius grid + global + candidate scale on BraTS (tumour slices)"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite fixedgrid --methods NONE \
       --n-negative 0 --jobs "$JOBS" --resume --out results/brats_grid

echo "== 3/5 same on Figshare, patient-independent (1 slice per patient, 233 slices)"
python scripts/run_experiments.py --dataset figshare --root "$FIGSHARE" --suite fixedgrid --methods NONE \
       --per-patient 1 --jobs "$JOBS" --resume --out results/figshare_grid

if [[ -n "${BRAIN_MASK_DIR:-}" ]]; then
  echo "== 4/5 Figshare with validated brain masks: grid + all baselines"
  python scripts/run_experiments.py --dataset figshare --root "$FIGSHARE" --suite fixedgrid --methods NONE \
         --per-patient 1 --brain-mask-dir "$BRAIN_MASK_DIR" --jobs "$JOBS" --resume --out results/figshare_grid_extmask
  python scripts/run_experiments.py --dataset figshare --root "$FIGSHARE" --no-ablation \
         --per-patient 1 --brain-mask-dir "$BRAIN_MASK_DIR" --jobs "$JOBS" --resume --out results/figshare_extmask
else
  echo "== 4/5 skipped (BRAIN_MASK_DIR not set)"
fi

echo "== 5/5 tables"
mkdir -p out/tables
python scripts/make_review_tables.py --figshare results/figshare_grid --brats results/brats_grid --tables out/tables
if [[ -n "${BRAIN_MASK_DIR:-}" ]]; then
  mkdir -p out/tables_extmask
  python scripts/make_review_tables.py --figshare results/figshare_grid_extmask --tables out/tables_extmask
fi
echo "done: send results/*_grid*, results/figshare_extmask and results/figshare/brainmask_check back for the write-up"
