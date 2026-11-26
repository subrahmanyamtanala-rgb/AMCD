#!/usr/bin/env bash
# Round-3 experiments. Resumable.
#   BRATS=/data/BraTS2021_Training ./run_revision2.sh
#   # Figshare is only meaningful with validated brain masks (the morphological mask is the whole head):
#   BRATS=... FIGSHARE=/data/figshare BRAIN_MASK_DIR=/data/figshare_brainmasks ./run_revision2.sh
# Needs results/brats_grid from run_revision.sh and results/brats from the main run.
# Rough time on a 2-core laptop: BraTS ~3-4 h; Figshare with masks ~3-4 h.
set -euo pipefail
: "${BRATS:?set BRATS to the BraTS 2021 training folder}"
JOBS="${JOBS:-2}"
cd "$(dirname "$0")"

echo "== 1/3 BraTS: fixed radii r_o 6-20 and oracle per-slice radii"
python scripts/run_experiments.py --dataset brats --root "$BRATS" --suite revision2 --methods NONE \
       --n-negative 0 --jobs "$JOBS" --resume --out results/brats_rev2

echo "== 2/3 analysis: calibrated fixed radius vs oracle vs adaptive scales vs region growing"
mkdir -p out/tables
python scripts/analyse_scale2.py --grid results/brats_grid --scale2 results/brats_scale2 \
       --main results/brats --tables out/tables

if [[ -n "${FIGSHARE:-}" && -n "${BRAIN_MASK_DIR:-}" ]]; then
  echo "== 3/3 Figshare with validated brain masks (grid + scale2 + all baselines, 1 slice/patient)"
  for SUITE in fixedgrid scale2; do
    python scripts/run_experiments.py --dataset figshare --root "$FIGSHARE" --suite "$SUITE" --methods NONE \
           --per-patient 1 --brain-mask-dir "$BRAIN_MASK_DIR" --jobs "$JOBS" --resume --out "results/figshare_${SUITE}_extmask"
  done
  python scripts/run_experiments.py --dataset figshare --root "$FIGSHARE" --no-ablation --per-patient 1 \
         --brain-mask-dir "$BRAIN_MASK_DIR" --jobs "$JOBS" --resume --out results/figshare_extmask
  python scripts/analyse_scale2.py --grid results/figshare_fixedgrid_extmask --scale2 results/figshare_scale2_extmask \
         --main results/figshare_extmask --tables out/tables_figshare_extmask
else
  echo "== 3/3 skipped (set FIGSHARE and BRAIN_MASK_DIR)"
fi
echo "done: send results/brats_scale2, out/tables and any results/figshare_*_extmask back"
