#!/bin/bash
#SBATCH --job-name=zs_brats_vis
#SBATCH --partition=cpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# BraTS test predictions -> MP4 overlays + local HTML viewer (brats_seg/visualize.py). CPU only: it reads the
# predictions saved by brats_seg/train.py (test_preds/), no model inference.
# Parameters via the environment:
#   RUN    training output dir (default: BRT-001, outputs/brats_auglora_140437)
#   TAG    output dir outputs/vis_<TAG>_<jobid> (default brt001)
#   EXTRA  extra visualize.py arguments (e.g. --n_cases 20, --cases a,b)
# 16 scans x ~140 slices: estimated 5-10 min, limit 30 min.

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
RUN=${RUN:-$PROJ/outputs/brats_auglora_140437}
TAG=${TAG:-brt001}
EXTRA=${EXTRA:-}
OUT=$PROJ/outputs/vis_${TAG}_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)  RUN=$RUN TAG=$TAG EXTRA=$EXTRA"

# shellcheck disable=SC2086
python -m brats_seg.visualize --root /mnt/scratch/dmshke874/zs_2026/brats \
  --split_json splits/brats_patient_70_15_15.json --run_dir "$RUN" --out_dir "$OUT" $EXTRA

du -sh "$OUT"/*
echo "finished $(date)"
