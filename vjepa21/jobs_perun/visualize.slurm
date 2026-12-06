#!/bin/bash
#SBATCH --job-name=zs_vis
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Out-of-fold predictions on whole test videos (vjepa_seg/visualize.py): MP4 overlays + local HTML viewer.
# Each video is predicted by the CV model of the fold whose test set contains it.
# Parameters via the environment:
#   RUNS   glob of CV run dirs (default: LUS-022 aug + LoRA, outputs/v2_cv_auglora_f*_*/stage1)
#   TAG    output dir outputs/vis_<TAG>_<jobid> (default lus022)
#   EXTRA  extra visualize.py arguments (e.g. --per_class 3, --videos a.mp4,b.mp4)
# ~18 videos x ~350 frames, one clip of 32 frames per frame: estimated 15-25 min, limit 1 h.

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
RUNS=${RUNS:-$PROJ/outputs/v2_cv_auglora_f*_*/stage1}
TAG=${TAG:-lus022}
EXTRA=${EXTRA:-}
OUT=$PROJ/outputs/vis_${TAG}_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)"
echo "RUNS=$RUNS TAG=$TAG EXTRA=$EXTRA"

# shellcheck disable=SC2086
python -m vjepa_seg.visualize \
  --data_root "$DATA" --csv "$DATA/frames_label_v2.csv" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --runs "$RUNS" --out_dir "$OUT" $EXTRA

du -sh "$OUT"
echo "finished $(date)"
