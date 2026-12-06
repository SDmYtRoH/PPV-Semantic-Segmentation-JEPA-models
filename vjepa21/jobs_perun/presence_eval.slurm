#!/bin/bash
#SBATCH --job-name=zs_pres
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

# Per-frame presence statistics of the CV segmentation models (vjepa_seg/presence_eval.py) on val + test of every
# fold: GT / predicted / intersection pixels and max probability per class. ~2,800 frames per fold, 5 folds:
# estimated 20 min, limit 1 h.
#   RUNS  glob of CV run dirs (default LUS-022 aug + LoRA);  TAG  output name (default lus022)

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
RUNS=${RUNS:-$PROJ/outputs/v2_cv_auglora_f*_*/stage1}
TAG=${TAG:-lus022}
mkdir -p "$PROJ/outputs/presence"

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)  RUNS=$RUNS"
python -m vjepa_seg.presence_eval \
  --data_root "$DATA" --csv "$DATA/frames_label_v2.csv" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --runs "$RUNS" --out "$PROJ/outputs/presence/presence_${TAG}_$SLURM_JOB_ID.json"
echo "finished $(date)"
