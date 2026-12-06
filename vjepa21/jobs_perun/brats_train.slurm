#!/bin/bash
#SBATCH --job-name=zs_brats
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# BraTS FLAIR tumour segmentation with the LUS-022 setup (brats_seg/train.py): V-JEPA 2.1 ViT-B + LoRA 8, DPT-lite,
# clip of 32 axial slices. 803 train cases x 8 slices = 6,424 clips/epoch, as many as LUS (LoRA ~8 min/epoch)
# -> ~2.5 h for 15 epochs + ~20 min full val/test inference; limit 5 h.
#   TAG  run name;  SPLIT  split file in splits/;  EXTRA  extra arguments (default --aug)

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
TAG=${TAG:-brats}
SPLIT=${SPLIT:-brats_patient_70_15_15.json}
EXTRA=${EXTRA:---aug}
OUT=$PROJ/outputs/${TAG}_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)  TAG=$TAG SPLIT=$SPLIT EXTRA=$EXTRA"
# shellcheck disable=SC2086
python -m brats_seg.train --root /mnt/scratch/dmshke874/zs_2026/brats --split_json "$PROJ/code/splits/$SPLIT" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$OUT" $EXTRA
echo "finished $(date)"
