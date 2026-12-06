#!/bin/bash
#SBATCH --job-name=zs_cls
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Frame-level presence classification (vjepa_seg/train_cls.py): frozen V-JEPA 2.1 ViT-B + attentive probe over all
# tokens of the 32-frame clip, 9 sigmoid outputs, one CV fold per job.
# Same data loading as segmentation (~1 h for 15 epochs), limit 2 h.
#   SPLIT  split file in splits/ (patient_v2_cv5_fold<k>.json);  TAG  run name;  EXTRA  extra arguments (e.g. --aug)
#   sbatch --job-name=zs_cls_f0 --export=ALL,TAG=cls_aug_f0,SPLIT=patient_v2_cv5_fold0.json,EXTRA=--aug jobs_perun/train_cls.slurm

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
TAG=${TAG:-cls}
SPLIT=${SPLIT:-patient_v2_cv5_fold0.json}
EXTRA=${EXTRA:-}
OUT=$PROJ/outputs/${TAG}_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  $(date)  TAG=$TAG SPLIT=$SPLIT EXTRA=$EXTRA"
# shellcheck disable=SC2086
python -m vjepa_seg.train_cls \
  --data_root "$DATA" --csv "$DATA/frames_label_v2.csv" --split_json "$PROJ/code/splits/$SPLIT" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --out_dir "$OUT" $EXTRA
echo "finished $(date)"
