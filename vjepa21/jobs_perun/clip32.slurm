#!/bin/bash
#SBATCH --job-name=zs_clip32
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012561
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Clip of 32 frames, both stages in ONE job (runs unattended, no job dependencies):
#   stage 1: frozen encoder, DPT decoder trained from scratch (features differ from the 16-frame clip)
#   stage 2: start from the stage 1 best decoder, unfreeze last K=4 blocks, lower lr, short schedule
#            (with 16 frames val peaked at epoch 4 and then overfitted)
# Resources = fair share of one GPU on a PERUN AI node (128 cores, 2.3 TB RAM, 8x H200).
#   sbatch jobs_perun/clip32.slurm

set -euo pipefail
PROJ=/mnt/home/dmshke874/dp/zs_2026
DATA=/mnt/scratch/dmshke874/zs_2026/revision_8
OUT=$PROJ/outputs/clip32_$SLURM_JOB_ID

source "$PROJ/venv/bin/activate"
export OMP_NUM_THREADS=1
cd "$PROJ/code"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  $(date)"

COMMON=(--data_root "$DATA" --csv "$DATA/frames_label_full_final_all.csv"
        --split_json "$PROJ/code/splits/measurement_70_15_15.json"
        --vjepa_repo "$PROJ/third_party/vjepa2" --ckpt "$PROJ/weights/vjepa2_1_vitb_dist_vitG_384.pt"
        --decoder dpt --clip_len 32 --batch_size 8 --num_workers 15 --save_preds 16)

echo "===== stage 1 (frozen encoder) $(date)"
python -m vjepa_seg.train_seg "${COMMON[@]}" --out_dir "$OUT/stage1" \
  --unfreeze_last_blocks 0 --epochs 15 --lr 1e-3

echo "===== stage 2 (last 4 blocks, low lr) $(date)"
python -m vjepa_seg.train_seg "${COMMON[@]}" --out_dir "$OUT/stage2_K4" \
  --init_from "$OUT/stage1/best.pt" --unfreeze_last_blocks 4 --epochs 6 --lr 5e-5 --backbone_lr 3e-6

echo "finished $(date)"
