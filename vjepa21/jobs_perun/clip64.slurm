#!/bin/bash
#SBATCH --job-name=zs_clip64
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --qos=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Clip of 64 frames (~2 s, 32 temporal token slots), stage 1 only: frozen encoder, DPT decoder from scratch.
# Same settings as LUS-009 (clip 32) so only the clip length changes. Stage 2 is skipped: it gave no test
# gain for 16 or 32 frames (LUS-007/008/010).
# clip 32 took 3.6 min/epoch; 64 frames ~2x encoder and image loading -> ~2 h estimated, limit 4 h.
# 96 GB RAM: a batch of 64-frame clips is ~0.9 GB, and 15 workers prefetch 2 batches each.
#   sbatch jobs_perun/clip64.slurm

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
OUT=$PROJ/outputs/clip64_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  $(date)"

echo "===== stage 1 (frozen encoder), clip 64 $(date)"
python -m vjepa_seg.train_seg \
  --data_root "$DATA" --csv "$DATA/frames_label_full_final_all.csv" \
  --split_json "$PROJ/code/splits/measurement_70_15_15.json" \
  --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt" \
  --decoder dpt --clip_len 64 --batch_size 8 --num_workers 15 --save_preds 16 \
  --out_dir "$OUT/stage1" --unfreeze_last_blocks 0 --epochs 15 --lr 1e-3

echo "finished $(date)"
